function halfToFloat(bits) {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const fraction = bits & 0x3ff;
  if (exponent === 0) {
    return sign * Math.pow(2, -14) * (fraction / 1024);
  }
  if (exponent === 31) {
    return fraction ? NaN : sign * Infinity;
  }
  return sign * Math.pow(2, exponent - 15) * (1 + fraction / 1024);
}

export function unpackTensors(buffer, tensors) {
  const result = {};
  for (const [name, entry] of Object.entries(tensors)) {
    const count = entry.shape.reduce((product, size) => product * size, 1);
    let values;
    if (entry.dtype === "float16") {
      const raw = new Uint16Array(buffer, entry.offset, count);
      values = new Float32Array(count);
      for (let index = 0; index < count; index += 1) {
        values[index] = halfToFloat(raw[index]);
      }
    } else if (entry.dtype === "int32") {
      values = new Int32Array(buffer.slice(entry.offset, entry.offset + 4 * count));
    } else {
      values = new Float32Array(buffer.slice(entry.offset, entry.offset + 4 * count));
    }
    result[name] = { values, shape: entry.shape };
  }
  return result;
}

function elu(value) {
  return value > 0 ? value : Math.expm1(value);
}

function softsign(value) {
  return value / (1 + Math.abs(value));
}

export function dense(weight, bias, rows, columns, input, output, activation) {
  for (let row = 0; row < rows; row += 1) {
    let sum0 = 0;
    let sum1 = 0;
    let sum2 = 0;
    let sum3 = 0;
    const offset = row * columns;
    let column = 0;
    for (; column + 3 < columns; column += 4) {
      sum0 += weight[offset + column] * input[column];
      sum1 += weight[offset + column + 1] * input[column + 1];
      sum2 += weight[offset + column + 2] * input[column + 2];
      sum3 += weight[offset + column + 3] * input[column + 3];
    }
    for (; column < columns; column += 1) {
      sum0 += weight[offset + column] * input[column];
    }
    const sum = (bias ? bias[row] : 0) + sum0 + sum1 + sum2 + sum3;
    output[row] = activation === 1 ? (sum > 0 ? sum : Math.expm1(sum)) : activation === 2 ? sum / (1 + Math.abs(sum)) : sum;
  }
  return output;
}

export function dense2(weight, bias, rows, columns, inputA, inputB, outputA, outputB, activation) {
  for (let row = 0; row < rows; row += 1) {
    let sumA0 = 0;
    let sumA1 = 0;
    let sumB0 = 0;
    let sumB1 = 0;
    const offset = row * columns;
    let column = 0;
    for (; column + 1 < columns; column += 2) {
      const w0 = weight[offset + column];
      const w1 = weight[offset + column + 1];
      sumA0 += w0 * inputA[column];
      sumA1 += w1 * inputA[column + 1];
      sumB0 += w0 * inputB[column];
      sumB1 += w1 * inputB[column + 1];
    }
    for (; column < columns; column += 1) {
      sumA0 += weight[offset + column] * inputA[column];
      sumB0 += weight[offset + column] * inputB[column];
    }
    const b = bias ? bias[row] : 0;
    const sumA = b + sumA0 + sumA1;
    const sumB = b + sumB0 + sumB1;
    outputA[row] = activation === 1 ? (sumA > 0 ? sumA : Math.expm1(sumA)) : sumA;
    outputB[row] = activation === 1 ? (sumB > 0 ? sumB : Math.expm1(sumB)) : sumB;
  }
}

class Convolution {
  constructor(weight, bias, inputChannels, outputChannels, rows, columns) {
    this.bias = bias;
    this.inputChannels = inputChannels;
    this.outputChannels = outputChannels;
    this.rows = rows;
    this.columns = columns;
    this.outputRows = Math.floor((rows + 2 - 3) / 2) + 1;
    this.outputColumns = Math.floor((columns + 2 - 3) / 2) + 1;
    const positions = this.outputRows * this.outputColumns;
    const taps = inputChannels * 9;
    this.taps = taps;
    this.gather = new Int32Array(taps * positions).fill(-1);
    for (let channel = 0; channel < inputChannels; channel += 1) {
      for (let kernelRow = 0; kernelRow < 3; kernelRow += 1) {
        for (let kernelColumn = 0; kernelColumn < 3; kernelColumn += 1) {
          const tap = (channel * 3 + kernelRow) * 3 + kernelColumn;
          for (let row = 0; row < this.outputRows; row += 1) {
            for (let column = 0; column < this.outputColumns; column += 1) {
              const sourceRow = 2 * row + kernelRow - 1;
              const sourceColumn = 2 * column + kernelColumn - 1;
              if (sourceRow >= 0 && sourceRow < rows && sourceColumn >= 0 && sourceColumn < columns) {
                this.gather[(row * this.outputColumns + column) * taps + tap] = channel * rows * columns + sourceRow * columns + sourceColumn;
              }
            }
          }
        }
      }
    }
    this.weight = weight;
    this.columnsBuffer = new Float32Array(taps * positions);
    this.output = new Float32Array(outputChannels * positions);
  }

  run(image) {
    const positions = this.outputRows * this.outputColumns;
    const taps = this.taps;
    const gather = this.gather;
    const buffer = this.columnsBuffer;
    for (let index = 0; index < buffer.length; index += 1) {
      const source = gather[index];
      buffer[index] = source >= 0 ? image[source] : 0;
    }
    const weight = this.weight;
    for (let out = 0; out < this.outputChannels; out += 1) {
      const weightBase = out * taps;
      const bias = this.bias[out];
      for (let position = 0; position < positions; position += 1) {
        const base = position * taps;
        let sum = bias;
        for (let tap = 0; tap < taps; tap += 1) {
          sum += weight[weightBase + tap] * buffer[base + tap];
        }
        this.output[out * positions + position] = sum > 0 ? sum : Math.expm1(sum);
      }
    }
    return this.output;
  }

  run2(imageA, imageB) {
    const positions = this.outputRows * this.outputColumns;
    const taps = this.taps;
    const gather = this.gather;
    if (!this.columnsBufferB) {
      this.columnsBufferB = new Float32Array(this.columnsBuffer.length);
      this.outputB = new Float32Array(this.output.length);
    }
    const bufferA = this.columnsBuffer;
    const bufferB = this.columnsBufferB;
    for (let index = 0; index < bufferA.length; index += 1) {
      const source = gather[index];
      bufferA[index] = source >= 0 ? imageA[source] : 0;
      bufferB[index] = source >= 0 ? imageB[source] : 0;
    }
    const weight = this.weight;
    for (let out = 0; out < this.outputChannels; out += 1) {
      const weightBase = out * taps;
      const bias = this.bias[out];
      for (let position = 0; position < positions; position += 1) {
        const base = position * taps;
        let sumA = bias;
        let sumB = bias;
        for (let tap = 0; tap < taps; tap += 1) {
          const w = weight[weightBase + tap];
          sumA += w * bufferA[base + tap];
          sumB += w * bufferB[base + tap];
        }
        this.output[out * positions + position] = sumA > 0 ? sumA : Math.expm1(sumA);
        this.outputB[out * positions + position] = sumB > 0 ? sumB : Math.expm1(sumB);
      }
    }
    return [this.output, this.outputB];
  }
}

function mirrored(input, index, sign, output) {
  for (let position = 0; position < output.length; position += 1) {
    output[position] = input[index[position]] * sign[position];
  }
  return output;
}

export class WalkerNet {
  constructor(tensors) {
    const get = (name) => tensors["walker/" + name].values;
    this.mean = get("normalizer._mean");
    this.inverseScale = get("normalizer._std").map((value) => 1 / (value + 0.01));
    this.baseDim = this.mean.length;
    this.channelScale = get("actor.patch_channel_scale");
    this.convolutions = [
      new Convolution(get("actor.encoder.0.weight"), get("actor.encoder.0.bias"), 2, 16, 25, 40),
      new Convolution(get("actor.encoder.2.weight"), get("actor.encoder.2.bias"), 16, 32, 13, 20),
      new Convolution(get("actor.encoder.4.weight"), get("actor.encoder.4.bias"), 32, 32, 7, 10),
    ];
    this.encoderWeight = get("actor.encoder.7.weight");
    this.encoderBias = get("actor.encoder.7.bias");
    this.inputWeight = get("actor.input_layer.weight");
    this.inputBias = get("actor.input_layer.bias");
    this.patchWeight = get("actor.patch_input_layer.weight");
    this.hidden = [1, 3, 5].map((index) => ({ weight: get("actor.hidden_layers." + index + ".weight"), bias: get("actor.hidden_layers." + index + ".bias") }));
    this.observationIndex = get("mirror_obs_index");
    this.observationSign = get("mirror_obs_sign");
    this.actionIndex = get("mirror_act_index");
    this.actionSign = get("mirror_act_sign");
    this.base = new Float32Array(this.baseDim);
    this.image = new Float32Array(2000);
    this.features = new Float32Array(64);
    this.layer0 = new Float32Array(512);
    this.layer0Patch = new Float32Array(512);
    this.layer1 = new Float32Array(256);
    this.layer2 = new Float32Array(128);
    this.mirrorBuffer = new Float32Array(this.baseDim + 2000);
  }

  single(observation) {
    for (let index = 0; index < this.baseDim; index += 1) {
      this.base[index] = (observation[index] - this.mean[index]) * this.inverseScale[index];
    }
    for (let index = 0; index < 2000; index += 1) {
      this.image[index] = observation[this.baseDim + index] * this.channelScale[index < 1000 ? 0 : 1];
    }
    let image = this.image;
    for (const convolution of this.convolutions) {
      image = convolution.run(image);
    }
    dense(this.encoderWeight, this.encoderBias, 64, 640, image, this.features, 1);
    dense(this.inputWeight, this.inputBias, 512, this.baseDim, this.base, this.layer0, 0);
    dense(this.patchWeight, null, 512, 64, this.features, this.layer0Patch, 0);
    for (let index = 0; index < 512; index += 1) {
      this.layer0[index] = elu(this.layer0[index] + this.layer0Patch[index]);
    }
    dense(this.hidden[0].weight, this.hidden[0].bias, 256, 512, this.layer0, this.layer1, 1);
    dense(this.hidden[1].weight, this.hidden[1].bias, 128, 256, this.layer1, this.layer2, 1);
    return dense(this.hidden[2].weight, this.hidden[2].bias, 24, 128, this.layer2, new Float32Array(24), 0);
  }

  act(observation) {
    const mirroredObservation = mirrored(observation, this.observationIndex, this.observationSign, this.mirrorBuffer);
    if (!this.baseB) {
      this.baseB = new Float32Array(this.baseDim);
      this.imageB = new Float32Array(2000);
      this.featuresB = new Float32Array(64);
      this.layer0B = new Float32Array(512);
      this.layer0PatchB = new Float32Array(512);
      this.layer1B = new Float32Array(256);
      this.layer2B = new Float32Array(128);
      this.outputA = new Float32Array(24);
      this.outputB = new Float32Array(24);
    }
    for (let index = 0; index < this.baseDim; index += 1) {
      this.base[index] = (observation[index] - this.mean[index]) * this.inverseScale[index];
      this.baseB[index] = (mirroredObservation[index] - this.mean[index]) * this.inverseScale[index];
    }
    for (let index = 0; index < 2000; index += 1) {
      const scale = this.channelScale[index < 1000 ? 0 : 1];
      this.image[index] = observation[this.baseDim + index] * scale;
      this.imageB[index] = mirroredObservation[this.baseDim + index] * scale;
    }
    let images = [this.image, this.imageB];
    for (const convolution of this.convolutions) {
      images = convolution.run2(images[0], images[1]);
    }
    dense2(this.encoderWeight, this.encoderBias, 64, 640, images[0], images[1], this.features, this.featuresB, 1);
    dense2(this.inputWeight, this.inputBias, 512, this.baseDim, this.base, this.baseB, this.layer0, this.layer0B, 0);
    dense2(this.patchWeight, null, 512, 64, this.features, this.featuresB, this.layer0Patch, this.layer0PatchB, 0);
    for (let index = 0; index < 512; index += 1) {
      this.layer0[index] = elu(this.layer0[index] + this.layer0Patch[index]);
      this.layer0B[index] = elu(this.layer0B[index] + this.layer0PatchB[index]);
    }
    dense2(this.hidden[0].weight, this.hidden[0].bias, 256, 512, this.layer0, this.layer0B, this.layer1, this.layer1B, 1);
    dense2(this.hidden[1].weight, this.hidden[1].bias, 128, 256, this.layer1, this.layer1B, this.layer2, this.layer2B, 1);
    dense2(this.hidden[2].weight, this.hidden[2].bias, 24, 128, this.layer2, this.layer2B, this.outputA, this.outputB, 0);
    const action = new Float32Array(24);
    for (let index = 0; index < 24; index += 1) {
      action[index] = Math.min(10, Math.max(-10, 0.5 * (this.outputA[index] + this.outputB[this.actionIndex[index]] * this.actionSign[index])));
    }
    return action;
  }
}

export class BalancerNet {
  constructor(tensors) {
    const get = (name) => tensors["balancer/" + name];
    this.mean = get("mean").values;
    this.scale = get("scale").values;
    this.layers = [0, 1, 2, 3].map((index) => ({ weight: get("weight_" + index).values, bias: get("bias_" + index).values, rows: get("weight_" + index).shape[0], columns: get("weight_" + index).shape[1] }));
    this.observationIndex = get("mirror_obs_index").values;
    this.observationSign = get("mirror_obs_sign").values;
    this.actionIndex = get("mirror_act_index").values;
    this.actionSign = get("mirror_act_sign").values;
    this.buffers = this.layers.map((layer) => new Float32Array(layer.rows));
    this.normalised = new Float32Array(this.mean.length);
    this.mirrorBuffer = new Float32Array(this.mean.length);
  }

  single(observation) {
    for (let index = 0; index < this.mean.length; index += 1) {
      this.normalised[index] = (observation[index] - this.mean[index]) / this.scale[index];
    }
    let hidden = this.normalised;
    this.layers.forEach((layer, index) => {
      hidden = dense(layer.weight, layer.bias, layer.rows, layer.columns, hidden, this.buffers[index], index < this.layers.length - 1 ? 1 : 0);
    });
    return Float32Array.from(hidden);
  }

  act(observation) {
    const plain = this.single(observation);
    const mirroredAction = this.single(mirrored(observation, this.observationIndex, this.observationSign, this.mirrorBuffer));
    const action = new Float32Array(plain.length);
    for (let index = 0; index < plain.length; index += 1) {
      action[index] = Math.min(10, Math.max(-10, 0.5 * (plain[index] + mirroredAction[this.actionIndex[index]] * this.actionSign[index])));
    }
    return action;
  }
}

export class SelectorNet {
  constructor(tensors, gap) {
    const get = (name) => tensors["selector/" + name];
    this.mean = get("mean").values;
    this.inverseScale = get("inverse_scale").values;
    this.layers = [0, 1, 2].map((index) => ({ weight: get("weight_" + index).values, bias: get("bias_" + index).values, rows: get("weight_" + index).shape[0], columns: get("weight_" + index).shape[1] }));
    this.halfGap = gap / 2;
    this.buffers = this.layers.map((layer) => new Float32Array(layer.rows));
    this.normalised = new Float32Array(this.mean.length);
  }

  balancerProbability(observation) {
    for (let index = 0; index < this.mean.length; index += 1) {
      this.normalised[index] = (observation[index] - this.mean[index]) * this.inverseScale[index];
    }
    let hidden = this.normalised;
    this.layers.forEach((layer, index) => {
      hidden = dense(layer.weight, layer.bias, layer.rows, layer.columns, hidden, this.buffers[index], index < this.layers.length - 1 ? 1 : 0);
    });
    const balancing = observation[observation.length - 10] > 0.5;
    const side = balancing ? -1 : 1;
    const walkerLogit = hidden[0] + this.halfGap * side;
    const balancerLogit = hidden[1] - this.halfGap * side;
    const gap = walkerLogit - balancerLogit;
    return gap >= 0 ? Math.exp(-gap) / (1 + Math.exp(-gap)) : 1 / (1 + Math.exp(gap));
  }
}

export class ActuatorNet {
  constructor(tensors) {
    const get = (name) => tensors["actuator/" + name].values;
    this.w0 = get("0.weight");
    this.b0 = get("0.bias");
    this.w1 = get("2.weight");
    this.b1 = get("2.bias");
    this.w2 = get("4.weight");
    this.b2 = get("4.bias");
    this.hidden0 = new Float32Array(32);
    this.hidden1 = new Float32Array(32);
    this.output = new Float32Array(1);
    this.inputs = new Float32Array(6);
  }

  torque(values) {
    const inputs = this.inputs;
    inputs.set(values);
    dense(this.w0, this.b0, 32, 6, inputs, this.hidden0, 2);
    dense(this.w1, this.b1, 32, 32, this.hidden0, this.hidden1, 2);
    return dense(this.w2, this.b2, 1, 32, this.hidden1, this.output, null)[0];
  }
}
