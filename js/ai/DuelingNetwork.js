// ============================================================
// Dueling Network Architecture using TensorFlow.js
//
// Input: 16 (flattened board, log2 normalized)
//
// Shared Layers:
//   Dense(256, ReLU) → Dense(256, ReLU)
//
// Value Stream:
//   Dense(128, ReLU) → Dense(1, Linear)
//
// Advantage Stream:
//   Dense(128, ReLU) → Dense(4, Linear)
//
// Combine:
//   Q(s,a) = V(s) + (A(s,a) - mean(A))
// ============================================================

export default class DuelingNetwork {

    /**
     * Build a Dueling Network model using the TF.js functional API.
     * @param {number} learningRate
     * @returns {tf.LayersModel} Compiled Dueling DQN model
     */
    static build(learningRate = 0.0001) {
        const input = tf.input({ shape: [16] });

        // Shared feature extraction layers
        const shared1 = tf.layers.dense({
            units: 256,
            activation: 'relu',
            kernelInitializer: 'heNormal',
            name: 'shared_dense_1'
        }).apply(input);

        const shared2 = tf.layers.dense({
            units: 256,
            activation: 'relu',
            kernelInitializer: 'heNormal',
            name: 'shared_dense_2'
        }).apply(shared1);

        // --- Value Stream ---
        const valueHidden = tf.layers.dense({
            units: 128,
            activation: 'relu',
            kernelInitializer: 'heNormal',
            name: 'value_dense'
        }).apply(shared2);

        const valueOutput = tf.layers.dense({
            units: 1,
            activation: 'linear',
            kernelInitializer: 'heNormal',
            name: 'value_output'
        }).apply(valueHidden);

        // --- Advantage Stream ---
        const advantageHidden = tf.layers.dense({
            units: 128,
            activation: 'relu',
            kernelInitializer: 'heNormal',
            name: 'advantage_dense'
        }).apply(shared2);

        const advantageOutput = tf.layers.dense({
            units: 4,
            activation: 'linear',
            kernelInitializer: 'heNormal',
            name: 'advantage_output'
        }).apply(advantageHidden);

        // --- Combine: Q(s,a) = V(s) + (A(s,a) - mean(A)) ---
        const combinedOutput = new DuelingCombineLayer({ name: 'dueling_combine' })
            .apply([valueOutput, advantageOutput]);

        const model = tf.model({
            inputs: input,
            outputs: combinedOutput
        });

        model.compile({
            optimizer: tf.train.adam(learningRate, undefined, undefined, undefined, true),
            loss: tf.losses.huberLoss
        });

        return model;
    }

    /**
     * Copy weights from source model to target model.
     * @param {tf.LayersModel} source
     * @param {tf.LayersModel} target
     */
    static copyWeights(source, target) {
        const sourceWeights = source.getWeights();
        target.setWeights(sourceWeights);
    }
}

// ============================================================
// Custom Layer: Dueling Combine
// Combines Value and Advantage streams into Q-values
// ============================================================
class DuelingCombineLayer extends tf.layers.Layer {
    constructor(config) {
        super(config);
    }

    computeOutputShape(inputShapes) {
        return inputShapes[1]; // Same shape as advantage: [batch, 4]
    }

    call(inputs) {
        return tf.tidy(() => {
            const value = inputs[0];      // [batch, 1]
            const advantage = inputs[1];   // [batch, 4]

            // mean(A) across action dimension
            const advantageMean = advantage.mean(-1, true); // [batch, 1]

            // Q = V + (A - mean(A))
            return value.add(advantage.sub(advantageMean));
        });
    }

    static get className() {
        return 'DuelingCombineLayer';
    }
}

// Register the custom layer so TF.js can serialize/deserialize it
tf.serialization.registerClass(DuelingCombineLayer);
