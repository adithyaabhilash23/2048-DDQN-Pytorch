export class Matrix {
    constructor(rows, cols) {
        this.rows = rows;
        this.cols = cols;
        this.data = Array(this.rows).fill().map(() => Array(this.cols).fill(0));
    }

    static fromArray(arr) {
        let m = new Matrix(arr.length, 1);
        for (let i = 0; i < arr.length; i++) {
            m.data[i][0] = arr[i];
        }
        return m;
    }

    toArray() {
        let arr = [];
        for (let i = 0; i < this.rows; i++) {
            for (let j = 0; j < this.cols; j++) {
                arr.push(this.data[i][j]);
            }
        }
        return arr;
    }

    randomize() {
        for (let i = 0; i < this.rows; i++) {
            for (let j = 0; j < this.cols; j++) {
                // He initialization
                this.data[i][j] = (Math.random() * 2 - 1) * Math.sqrt(2 / this.cols);
            }
        }
    }

    add(n) {
        if (n instanceof Matrix) {
            for (let i = 0; i < this.rows; i++) {
                for (let j = 0; j < this.cols; j++) {
                    this.data[i][j] += n.data[i][j];
                }
            }
        } else {
            for (let i = 0; i < this.rows; i++) {
                for (let j = 0; j < this.cols; j++) {
                    this.data[i][j] += n;
                }
            }
        }
    }

    static subtract(a, b) {
        let result = new Matrix(a.rows, a.cols);
        for (let i = 0; i < a.rows; i++) {
            for (let j = 0; j < a.cols; j++) {
                result.data[i][j] = a.data[i][j] - b.data[i][j];
            }
        }
        return result;
    }

    static multiply(a, b) {
        if (a.cols !== b.rows) {
            console.error("Columns of A must match rows of B.");
            return undefined;
        }
        let result = new Matrix(a.rows, b.cols);
        for (let i = 0; i < result.rows; i++) {
            for (let j = 0; j < result.cols; j++) {
                let sum = 0;
                for (let k = 0; k < a.cols; k++) {
                    sum += a.data[i][k] * b.data[k][j];
                }
                result.data[i][j] = sum;
            }
        }
        return result;
    }

    multiply(n) {
        if (n instanceof Matrix) {
            for (let i = 0; i < this.rows; i++) {
                for (let j = 0; j < this.cols; j++) {
                    this.data[i][j] *= n.data[i][j];
                }
            }
        } else {
            for (let i = 0; i < this.rows; i++) {
                for (let j = 0; j < this.cols; j++) {
                    this.data[i][j] *= n;
                }
            }
        }
    }

    map(func) {
        for (let i = 0; i < this.rows; i++) {
            for (let j = 0; j < this.cols; j++) {
                let val = this.data[i][j];
                this.data[i][j] = func(val, i, j);
            }
        }
    }

    static map(matrix, func) {
        let result = new Matrix(matrix.rows, matrix.cols);
        for (let i = 0; i < matrix.rows; i++) {
            for (let j = 0; j < matrix.cols; j++) {
                let val = matrix.data[i][j];
                result.data[i][j] = func(val, i, j);
            }
        }
        return result;
    }

    static transpose(matrix) {
        let result = new Matrix(matrix.cols, matrix.rows);
        for (let i = 0; i < matrix.rows; i++) {
            for (let j = 0; j < matrix.cols; j++) {
                result.data[j][i] = matrix.data[i][j];
            }
        }
        return result;
    }
}

export class NeuralNetwork {
    constructor(inputNodes, hiddenNodes1, hiddenNodes2, outputNodes) {
        this.inputNodes = inputNodes;
        this.hiddenNodes1 = hiddenNodes1;
        this.hiddenNodes2 = hiddenNodes2;
        this.outputNodes = outputNodes;

        this.weights_ih1 = new Matrix(this.hiddenNodes1, this.inputNodes);
        this.weights_h1h2 = new Matrix(this.hiddenNodes2, this.hiddenNodes1);
        this.weights_h2o = new Matrix(this.outputNodes, this.hiddenNodes2);
        
        this.weights_ih1.randomize();
        this.weights_h1h2.randomize();
        this.weights_h2o.randomize();

        this.bias_h1 = new Matrix(this.hiddenNodes1, 1);
        this.bias_h2 = new Matrix(this.hiddenNodes2, 1);
        this.bias_o = new Matrix(this.outputNodes, 1);
        
        this.bias_h1.randomize();
        this.bias_h2.randomize();
        this.bias_o.randomize();

        this.learningRate = 0.001;
    }

    // ReLU activation
    static relu(x) {
        return Math.max(0, x);
    }

    // Derivative of ReLU
    static dRelu(x) {
        return x > 0 ? 1 : 0;
    }

    predict(inputArray) {
        let inputs = Matrix.fromArray(inputArray);

        // Hidden Layer 1
        let hidden1 = Matrix.multiply(this.weights_ih1, inputs);
        hidden1.add(this.bias_h1);
        hidden1.map(NeuralNetwork.relu);

        // Hidden Layer 2
        let hidden2 = Matrix.multiply(this.weights_h1h2, hidden1);
        hidden2.add(this.bias_h2);
        hidden2.map(NeuralNetwork.relu);

        // Output Layer (Linear for Q-values)
        let outputs = Matrix.multiply(this.weights_h2o, hidden2);
        outputs.add(this.bias_o);

        return outputs.toArray();
    }

    train(inputArray, targetArray) {
        let inputs = Matrix.fromArray(inputArray);

        // FORWARD PASS
        let hidden1 = Matrix.multiply(this.weights_ih1, inputs);
        hidden1.add(this.bias_h1);
        let hidden1_activated = Matrix.map(hidden1, NeuralNetwork.relu);

        let hidden2 = Matrix.multiply(this.weights_h1h2, hidden1_activated);
        hidden2.add(this.bias_h2);
        let hidden2_activated = Matrix.map(hidden2, NeuralNetwork.relu);

        let outputs = Matrix.multiply(this.weights_h2o, hidden2_activated);
        outputs.add(this.bias_o);
        // output layer is linear, so activation is just f(x)=x, f'(x)=1

        let targets = Matrix.fromArray(targetArray);

        // BACKWARD PASS
        // 1. Output Layer Errors
        let outputErrors = Matrix.subtract(targets, outputs);
        
        // Output Layer Gradients
        let gradients_o = Matrix.map(outputs, () => 1); // derivative of linear is 1
        gradients_o.multiply(outputErrors);
        gradients_o.multiply(this.learningRate);

        // Hidden 2 -> Output Deltas
        let hidden2_T = Matrix.transpose(hidden2_activated);
        let weights_h2o_deltas = Matrix.multiply(gradients_o, hidden2_T);

        // Update Hidden 2 -> Output Weights & Biases
        this.weights_h2o.add(weights_h2o_deltas);
        this.bias_o.add(gradients_o);

        // 2. Hidden Layer 2 Errors
        let weights_h2o_T = Matrix.transpose(this.weights_h2o);
        let hidden2Errors = Matrix.multiply(weights_h2o_T, outputErrors);

        // Hidden Layer 2 Gradients
        let gradients_h2 = Matrix.map(hidden2, NeuralNetwork.dRelu);
        gradients_h2.multiply(hidden2Errors);
        gradients_h2.multiply(this.learningRate);

        // Hidden 1 -> Hidden 2 Deltas
        let hidden1_T = Matrix.transpose(hidden1_activated);
        let weights_h1h2_deltas = Matrix.multiply(gradients_h2, hidden1_T);

        // Update Hidden 1 -> Hidden 2 Weights & Biases
        this.weights_h1h2.add(weights_h1h2_deltas);
        this.bias_h2.add(gradients_h2);

        // 3. Hidden Layer 1 Errors
        let weights_h1h2_T = Matrix.transpose(this.weights_h1h2);
        let hidden1Errors = Matrix.multiply(weights_h1h2_T, hidden2Errors);

        // Hidden Layer 1 Gradients
        let gradients_h1 = Matrix.map(hidden1, NeuralNetwork.dRelu);
        gradients_h1.multiply(hidden1Errors);
        gradients_h1.multiply(this.learningRate);

        // Input -> Hidden 1 Deltas
        let inputs_T = Matrix.transpose(inputs);
        let weights_ih1_deltas = Matrix.multiply(gradients_h1, inputs_T);

        // Update Input -> Hidden 1 Weights & Biases
        this.weights_ih1.add(weights_ih1_deltas);
        this.bias_h1.add(gradients_h1);
    }
    
    clone() {
        let nn = new NeuralNetwork(this.inputNodes, this.hiddenNodes1, this.hiddenNodes2, this.outputNodes);
        // Copy weights
        nn.weights_ih1 = Matrix.map(this.weights_ih1, x => x);
        nn.weights_h1h2 = Matrix.map(this.weights_h1h2, x => x);
        nn.weights_h2o = Matrix.map(this.weights_h2o, x => x);
        
        // Copy biases
        nn.bias_h1 = Matrix.map(this.bias_h1, x => x);
        nn.bias_h2 = Matrix.map(this.bias_h2, x => x);
        nn.bias_o = Matrix.map(this.bias_o, x => x);
        return nn;
    }
}
