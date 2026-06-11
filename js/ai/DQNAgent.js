import { NeuralNetwork } from './NeuralNetwork.js';
import { ReplayMemory } from './ReplayMemory.js';

export class DQNAgent {
    constructor() {
        // 16 inputs (board state), 128 hidden1, 128 hidden2, 4 outputs (Q-values for UP, RIGHT, DOWN, LEFT)
        this.policyNet = new NeuralNetwork(16, 128, 128, 4);
        this.targetNet = this.policyNet.clone();
        
        this.memory = new ReplayMemory(10000);
        this.batchSize = 64;
        
        this.gamma = 0.99; // Discount factor
        this.epsilon = 1.0; // Exploration rate
        this.epsilonMin = 0.01;
        this.epsilonDecay = 0.995;
        
        this.updateTargetFreq = 100;
        this.stepCount = 0;
        
        this.actions = ['UP', 'RIGHT', 'DOWN', 'LEFT'];
    }

    // Convert board grid to flattened array normalized
    getState(board) {
        let state = [];
        for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
                // Normalize by max log2 value (say 16 for 65536)
                let val = board.grid[r][c];
                state.push(val === 0 ? 0 : Math.log2(val) / 16);
            }
        }
        return state;
    }

    // Epsilon-greedy action selection
    act(stateStr, availableMoves) {
        // We receive the flattened state from getState()
        
        if (Math.random() < this.epsilon) {
            // Random valid move
            const move = availableMoves[Math.floor(Math.random() * availableMoves.length)];
            return this.actions.indexOf(move);
        }

        // Exploit
        const qValues = this.policyNet.predict(stateStr);
        
        // Find highest Q-value among VALID moves only
        let bestAction = -1;
        let maxQ = -Infinity;

        for (let i = 0; i < this.actions.length; i++) {
            if (availableMoves.includes(this.actions[i])) {
                if (qValues[i] > maxQ) {
                    maxQ = qValues[i];
                    bestAction = i;
                }
            }
        }

        // Fallback to random if something goes wrong
        if (bestAction === -1) {
             const move = availableMoves[Math.floor(Math.random() * availableMoves.length)];
             return this.actions.indexOf(move);
        }

        return bestAction;
    }

    train() {
        if (this.memory.length() < this.batchSize) return;

        const batch = this.memory.sample(this.batchSize);

        for (let i = 0; i < batch.length; i++) {
            const { state, action, reward, nextState, done } = batch[i];

            // Current Q values
            let targetQValues = this.policyNet.predict(state);

            if (done) {
                targetQValues[action] = reward;
            } else {
                // Double DQN / or Standard target update
                let nextTargetQs = this.targetNet.predict(nextState);
                let maxNextQ = Math.max(...nextTargetQs);
                targetQValues[action] = reward + this.gamma * maxNextQ;
            }

            // Train policy network on this experience
            this.policyNet.train(state, targetQValues);
        }

        // Decay epsilon
        if (this.epsilon > this.epsilonMin) {
            this.epsilon *= this.epsilonDecay;
        }

        this.stepCount++;
        
        // Sync target network
        if (this.stepCount % this.updateTargetFreq === 0) {
            this.targetNet = this.policyNet.clone();
        }
    }
}
