import type { ArchitectureReport } from './infer'
import type { InputSpec, LayerNode } from './types'

export function generatePyTorch(input: InputSpec, layers: LayerNode[], report: ArchitectureReport): string {
  const lines: string[] = []
  if (report.hasErrors) {
    lines.push('# WARNING: Fix the shape errors highlighted in the builder before running this model.')
    lines.push('')
  }
  lines.push('import torch')
  lines.push('import torch.nn as nn')
  lines.push('')
  lines.push('')
  lines.push('class CustomNet(nn.Module):')
  lines.push('    def __init__(self):')
  lines.push('        super().__init__()')

  if (!layers.length) {
    lines.push('        self.net = nn.Identity()')
  } else {
    layers.forEach((layer, idx) => {
      const inf = report.steps[idx]
      const p = layer.params
      const name = `layer_${idx + 1}`
      let expr = 'nn.Identity()'
      switch (layer.kind) {
        case 'Linear': {
          const inF = inf?.inputShape ? inf.inputShape.dims[inf.inputShape.dims.length - 1] : 1
          expr = `nn.Linear(${inF}, ${p.outFeatures ?? 64}, bias=${p.bias !== false ? 'True' : 'False'})`
          break
        }
        case 'Conv2d': {
          const cIn = inf?.inputShape?.dims[1] ?? 1
          expr = `nn.Conv2d(${cIn}, ${p.outChannels ?? 32}, kernel_size=${p.kernelSize ?? 3}, stride=${p.stride ?? 1}, padding=${p.padding ?? 0}, bias=${p.bias !== false ? 'True' : 'False'})`
          break
        }
        case 'MaxPool2d':
          expr = `nn.MaxPool2d(kernel_size=${p.kernelSize ?? 2}, stride=${p.stride ?? 2}, padding=${p.padding ?? 0})`
          break
        case 'AvgPool2d':
          expr = `nn.AvgPool2d(kernel_size=${p.kernelSize ?? 2}, stride=${p.stride ?? 2}, padding=${p.padding ?? 0})`
          break
        case 'AdaptiveAvgPool2d':
          expr = `nn.AdaptiveAvgPool2d((${p.outH ?? 1}, ${p.outW ?? 1}))`
          break
        case 'Flatten':
          expr = 'nn.Flatten()'
          break
        case 'BatchNorm1d':
          expr = `nn.BatchNorm1d(${inf?.inputShape?.dims[1] ?? 1})`
          break
        case 'BatchNorm2d':
          expr = `nn.BatchNorm2d(${inf?.inputShape?.dims[1] ?? 1})`
          break
        case 'Dropout':
          expr = `nn.Dropout(p=${(p.p ?? 0.25).toFixed(2)})`
          break
        case 'Embedding':
          expr = `nn.Embedding(${p.numEmbeddings ?? 5000}, ${p.embeddingDim ?? 64})`
          break
        case 'LSTM': {
          const dIn = inf?.inputShape?.dims[2] ?? 1
          expr = `nn.LSTM(${dIn}, ${p.hiddenSize ?? 64}, num_layers=${p.numLayers ?? 1}, batch_first=True)`
          break
        }
        case 'GRU': {
          const dIn = inf?.inputShape?.dims[2] ?? 1
          expr = `nn.GRU(${dIn}, ${p.hiddenSize ?? 64}, num_layers=${p.numLayers ?? 1}, batch_first=True)`
          break
        }
        case 'ReLU':
          expr = 'nn.ReLU()'
          break
        case 'LeakyReLU':
          expr = `nn.LeakyReLU(negative_slope=${p.negativeSlope ?? 0.01})`
          break
        case 'GELU':
          expr = 'nn.GELU()'
          break
        case 'Sigmoid':
          expr = 'nn.Sigmoid()'
          break
        case 'Tanh':
          expr = 'nn.Tanh()'
          break
        case 'Softmax':
          expr = `nn.Softmax(dim=${p.dim ?? -1})`
          break
      }
      const shapeComment = inf?.outputShape ? `  # -> [${inf.outputShape.dims.map((d, i) => (i === 0 ? 'N' : d)).join(', ')}]` : ''
      lines.push(`        self.${name} = ${expr}${shapeComment}`)
    })
  }

  lines.push('')
  lines.push('    def forward(self, x):')
  if (!layers.length) {
    lines.push('        return self.net(x)')
  } else {
    layers.forEach((layer, idx) => {
      const name = `layer_${idx + 1}`
      if (layer.kind === 'LSTM' || layer.kind === 'GRU') {
        lines.push(`        x, _ = self.${name}(x)`)
        if (layer.params.returnLastOnly !== false) {
          lines.push('        x = x[:, -1, :]  # keep last time step')
        }
      } else {
        lines.push(`        x = self.${name}(x)`)
      }
    })
    lines.push('        return x')
  }

  lines.push('')
  lines.push('')
  lines.push('if __name__ == "__main__":')
  lines.push('    model = CustomNet()')
  if (input.mode === 'image') {
    lines.push(`    dummy = torch.randn(4, ${input.channels}, ${input.height}, ${input.width})`)
  } else if (input.mode === 'vector') {
    lines.push(`    dummy = torch.randn(4, ${input.features})`)
  } else if (input.mode === 'sequence_tokens') {
    lines.push(`    dummy = torch.randint(0, ${input.vocabSize}, (4, ${input.seqLen}))`)
  } else {
    lines.push(`    dummy = torch.randn(4, ${input.seqLen}, ${input.seqFeatures})`)
  }
  lines.push('    out = model(dummy)')
  lines.push('    n_params = sum(p.numel() for p in model.parameters())')
  lines.push('    print(f"Output shape: {tuple(out.shape)} | Params: {n_params:,}")')

  return lines.join('\n')
}

export function generateKeras(input: InputSpec, layers: LayerNode[], report: ArchitectureReport): string {
  const lines: string[] = []
  if (report.hasErrors) {
    lines.push('# WARNING: Fix the shape errors highlighted in the builder before running.')
    lines.push('')
  }
  lines.push('import tensorflow as tf')
  lines.push('from tensorflow.keras import layers, models')
  lines.push('')
  lines.push('model = models.Sequential([')
  if (input.mode === 'image') {
    lines.push(`    layers.Input(shape=(${input.height}, ${input.width}, ${input.channels})),  # channels-last`)
  } else if (input.mode === 'vector') {
    lines.push(`    layers.Input(shape=(${input.features},)),`)
  } else if (input.mode === 'sequence_tokens') {
    lines.push(`    layers.Input(shape=(${input.seqLen},), dtype="int32"),`)
  } else {
    lines.push(`    layers.Input(shape=(${input.seqLen}, ${input.seqFeatures})),`)
  }

  layers.forEach((layer) => {
    const p = layer.params
    switch (layer.kind) {
      case 'Linear':
        lines.push(`    layers.Dense(${p.outFeatures ?? 64}, use_bias=${p.bias !== false ? 'True' : 'False'}),`)
        break
      case 'Conv2d':
        lines.push(
          `    layers.Conv2D(${p.outChannels ?? 32}, kernel_size=${p.kernelSize ?? 3}, strides=${p.stride ?? 1}, padding="${(p.padding ?? 0) > 0 ? 'same' : 'valid'}", use_bias=${p.bias !== false ? 'True' : 'False'}),`,
        )
        break
      case 'MaxPool2d':
        lines.push(`    layers.MaxPooling2D(pool_size=${p.kernelSize ?? 2}, strides=${p.stride ?? 2}),`)
        break
      case 'AvgPool2d':
        lines.push(`    layers.AveragePooling2D(pool_size=${p.kernelSize ?? 2}, strides=${p.stride ?? 2}),`)
        break
      case 'AdaptiveAvgPool2d':
        lines.push('    layers.GlobalAveragePooling2D(),')
        break
      case 'Flatten':
        lines.push('    layers.Flatten(),')
        break
      case 'BatchNorm1d':
      case 'BatchNorm2d':
        lines.push('    layers.BatchNormalization(),')
        break
      case 'Dropout':
        lines.push(`    layers.Dropout(${(p.p ?? 0.25).toFixed(2)}),`)
        break
      case 'Embedding':
        lines.push(`    layers.Embedding(input_dim=${p.numEmbeddings ?? 5000}, output_dim=${p.embeddingDim ?? 64}),`)
        break
      case 'LSTM':
        lines.push(`    layers.LSTM(${p.hiddenSize ?? 64}, return_sequences=${p.returnLastOnly === false ? 'True' : 'False'}),`)
        break
      case 'GRU':
        lines.push(`    layers.GRU(${p.hiddenSize ?? 64}, return_sequences=${p.returnLastOnly === false ? 'True' : 'False'}),`)
        break
      case 'ReLU':
        lines.push('    layers.ReLU(),')
        break
      case 'LeakyReLU':
        lines.push(`    layers.LeakyReLU(negative_slope=${p.negativeSlope ?? 0.01}),`)
        break
      case 'GELU':
        lines.push('    layers.Activation("gelu"),')
        break
      case 'Sigmoid':
        lines.push('    layers.Activation("sigmoid"),')
        break
      case 'Tanh':
        lines.push('    layers.Activation("tanh"),')
        break
      case 'Softmax':
        lines.push('    layers.Softmax(),')
        break
    }
  })

  lines.push('])')
  lines.push('')
  lines.push('model.summary()')
  return lines.join('\n')
}
