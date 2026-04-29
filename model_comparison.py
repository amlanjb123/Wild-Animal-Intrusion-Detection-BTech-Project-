import matplotlib.pyplot as plt
import numpy as np

# Model parameters
models = ['YOLOv8', 'YOLOv11', 'DETR']

# Training parameters
batch_sizes = [16, 16, 16]
learning_rates = [0.01, 0.01, 0.0001]
epochs = [100, 100, 100]
image_sizes = [640, 640, 1024]

# Model architecture parameters
backbone_depths = [None, None, 50]  # DETR uses ResNet-50
attention_heads = [None, None, 8]   # DETR specific
transformer_layers = [None, None, 6] # DETR specific

# Loss parameters
box_loss_weights = [7.5, 7.5, 5.0]  # Box regression loss weights
cls_loss_weights = [0.5, 0.5, 1.0]  # Classification loss weights

# Create figure with subplots
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Model Parameter Comparison', fontsize=16)

# Plot 1: Training Parameters
x = np.arange(len(models))
width = 0.25

ax1.bar(x - width, batch_sizes, width, label='Batch Size')
ax1.bar(x, learning_rates, width, label='Learning Rate')
ax1.bar(x + width, epochs, width, label='Epochs')

ax1.set_ylabel('Value')
ax1.set_title('Training Parameters')
ax1.set_xticks(x)
ax1.set_xticklabels(models)
ax1.legend()

# Plot 2: Model Architecture
ax2.bar(x, image_sizes, width, label='Image Size')
ax2.bar(x + width, [d if d is not None else 0 for d in backbone_depths], width, label='Backbone Depth')
ax2.bar(x + 2*width, [h if h is not None else 0 for h in attention_heads], width, label='Attention Heads')

ax2.set_ylabel('Value')
ax2.set_title('Architecture Parameters')
ax2.set_xticks(x + width)
ax2.set_xticklabels(models)
ax2.legend()

# Plot 3: Loss Weights
ax3.bar(x, box_loss_weights, width, label='Box Loss Weight')
ax3.bar(x + width, cls_loss_weights, width, label='Classification Loss Weight')

ax3.set_ylabel('Weight')
ax3.set_title('Loss Weights')
ax3.set_xticks(x + width/2)
ax3.set_xticklabels(models)
ax3.legend()

# Plot 4: Additional Parameters
nms_thresholds = [0.7, 0.7, 0.5]
conf_thresholds = [0.25, 0.25, 0.7]
max_detections = [300, 300, 100]

ax4.bar(x - width, nms_thresholds, width, label='NMS Threshold')
ax4.bar(x, conf_thresholds, width, label='Confidence Threshold')
ax4.bar(x + width, max_detections, width, label='Max Detections')

ax4.set_ylabel('Value')
ax4.set_title('Detection Parameters')
ax4.set_xticks(x)
ax4.set_xticklabels(models)
ax4.legend()

plt.tight_layout()
plt.savefig('model_comparison.png')
plt.close() 