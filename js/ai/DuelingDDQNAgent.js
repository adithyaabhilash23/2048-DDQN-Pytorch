// ============================================================
// Dueling Double DQN Agent
//
// Features:
//   - Dueling Network Architecture (V + A streams)
//   - Double DQN update (decouple action selection / evaluation)
//   - Experience Replay
//   - Epsilon-Greedy Exploration with decay
//   - Target Network with periodic sync
//   - Model save/load via IndexedDB
// ============================================================

import DuelingNetwork from './DuelingNetwork.js';
import ReplayMemory from './ReplayMemory.js';
import MoveLogic from '../engine/MoveLogic.js';

export default class DuelingDDQNAgent {
    constructor(config = {}) {
        // Hyperparameters
        this.gamma = config.gamma ?? 0.99;
        this.epsilon = config.epsilon ?? 1.0;
        this.epsilonMin = config.epsilonMin ?? 0.05;
        this.epsilonDecay = config.epsilonDecay ?? 0.9995;
        this.batchSize = config.batchSize ?? 64;
        this.memoryCapacity = config.memoryCapacity ?? 50000;
        this.targetUpdateFreq = config.targetUpdateFreq ?? 500;
        this.learningRate = config.learningRate ?? 0.00025;

        // Networks
        this.policyNet = DuelingNetwork.build();
        this.targetNet = DuelingNetwork.build();
        DuelingNetwork.copyWeights(this.policyNet, this.targetNet);

        // Replay Memory
        this.memory = new ReplayMemory(this.memoryCapacity);

        // Counters
        this.stepCount = 0;
        this.trainCount = 0;
        this.lastLoss = 0;

        // Action mapping
        this.actions = ['UP', 'DOWN', 'LEFT', 'RIGHT'];
    }

    // ========================================================
    // STATE REPRESENTATION
    // Convert board grid → flat array of log2-normalized values
    // ========================================================
    getState(board) {
        const state = new Float32Array(16);
        let idx = 0;
        for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
                const val = board.grid[r][c];
                state[idx++] = val === 0 ? 0 : Math.log2(val) / 16;
            }
        }
        return state;
    }

    // ========================================================
    // GET AVAILABLE MOVES
    // ========================================================
    getAvailableMoves(board) {
        const available = [];
        for (let i = 0; i < this.actions.length; i++) {
            const { moved } = MoveLogic.slide(board, this.actions[i]);
            if (moved) available.push(i);
        }
        return available;
    }

    // ========================================================
    // EPSILON-GREEDY ACTION SELECTION
    // ========================================================
    selectAction(state, availableMoves) {
        if (availableMoves.length === 0) return -1;

        // Explore
        if (Math.random() < this.epsilon) {
            return availableMoves[Math.floor(Math.random() * availableMoves.length)];
        }

        // Exploit
        return tf.tidy(() => {
            const input = tf.tensor2d([state]);
            const qValues = this.policyNet.predict(input);
            const qArray = qValues.dataSync();

            // Pick the best Q-value among VALID moves only
            let bestAction = availableMoves[0];
            let bestQ = -Infinity;

            for (const a of availableMoves) {
                if (qArray[a] > bestQ) {
                    bestQ = qArray[a];
                    bestAction = a;
                }
            }

            return bestAction;
        });
    }

    // ========================================================
    // GET BEST MOVE (for gameplay integration)
    // Returns { move, confidence, reasons }
    // ========================================================
    getBestMove(board) {
        const state = this.getState(board);
        const available = this.getAvailableMoves(board);

        if (available.length === 0) {
            return { move: null, confidence: 0, reasons: ['No valid moves'] };
        }

        const result = tf.tidy(() => {
            const input = tf.tensor2d([state]);
            const qValues = this.policyNet.predict(input);
            const qArray = qValues.dataSync();

            let bestAction = available[0];
            let bestQ = -Infinity;
            const actionQs = {};

            for (const a of available) {
                actionQs[this.actions[a]] = qArray[a].toFixed(2);
                if (qArray[a] > bestQ) {
                    bestQ = qArray[a];
                    bestAction = a;
                }
            }

            // Calculate confidence from Q-value spread
            const validQs = available.map(a => qArray[a]);
            validQs.sort((a, b) => b - a);
            let confidence = 70;
            if (validQs.length >= 2) {
                const gap = validQs[0] - validQs[1];
                confidence = Math.min(99, Math.max(50, Math.floor(50 + gap * 10)));
            }

            const reasons = [
                `✓ DQN Q-value: ${bestQ.toFixed(2)}`,
                `✓ Epsilon: ${this.epsilon.toFixed(4)}`,
                `✓ Training steps: ${this.trainCount}`
            ];

            for (const [dir, q] of Object.entries(actionQs)) {
                reasons.push(`  ${dir}: Q=${q}`);
            }

            return {
                move: this.actions[bestAction],
                confidence,
                reasons
            };
        });

        return result;
    }

    // ========================================================
    // STORE EXPERIENCE
    // ========================================================
    remember(state, action, reward, nextState, done) {
        this.memory.push(state, action, reward, nextState, done);
        this.stepCount++;
    }

    // ========================================================
    // TRAIN ON A MINI-BATCH (Double DQN)
    // ========================================================
    async trainStep() {
        if (this.memory.length < this.batchSize) return 0;

        const batch = this.memory.sample(this.batchSize);

        const states = batch.map(e => Array.from(e.state));
        const nextStates = batch.map(e => Array.from(e.nextState));
        const actions = batch.map(e => e.action);
        const rewards = batch.map(e => e.reward);
        const dones = batch.map(e => e.done);

        const loss = tf.tidy(() => {
            const statesTensor = tf.tensor2d(states);
            const nextStatesTensor = tf.tensor2d(nextStates);

            // Current Q-values from policy network
            const currentQs = this.policyNet.predict(statesTensor);

            // --- Double DQN ---
            // Use POLICY net to SELECT best action for next state
            const nextQsPolicy = this.policyNet.predict(nextStatesTensor);
            // Use TARGET net to EVALUATE Q-value of that action
            const nextQsTarget = this.targetNet.predict(nextStatesTensor);

            const nextQsPolicyArray = nextQsPolicy.arraySync();
            const nextQsTargetArray = nextQsTarget.arraySync();
            const currentQsArray = currentQs.arraySync();

            // Build targets
            for (let i = 0; i < this.batchSize; i++) {
                if (dones[i]) {
                    currentQsArray[i][actions[i]] = rewards[i];
                } else {
                    // Double DQN: select action with policy, evaluate with target
                    const bestNextAction = nextQsPolicyArray[i].indexOf(
                        Math.max(...nextQsPolicyArray[i])
                    );
                    const targetQ = rewards[i] + this.gamma * nextQsTargetArray[i][bestNextAction];
                    currentQsArray[i][actions[i]] = targetQ;
                }
            }

            const targetTensor = tf.tensor2d(currentQsArray);
            return targetTensor;
        });

        // Actual gradient update (must be outside tf.tidy for async)
        const statesTensor = tf.tensor2d(states);
        const history = await this.policyNet.fit(statesTensor, loss, {
            epochs: 1,
            batchSize: this.batchSize,
            verbose: 0
        });

        this.lastLoss = history.history.loss[0];

        // Cleanup
        statesTensor.dispose();
        loss.dispose();

        this.trainCount++;

        // Decay epsilon
        if (this.epsilon > this.epsilonMin) {
            this.epsilon *= this.epsilonDecay;
        }

        // Sync target network
        if (this.trainCount % this.targetUpdateFreq === 0) {
            DuelingNetwork.copyWeights(this.policyNet, this.targetNet);
        }

        return this.lastLoss;
    }

    // ========================================================
    // MODEL PERSISTENCE
    // ========================================================
    async saveModel(path = 'indexeddb://2048-dueling-ddqn') {
        await this.policyNet.save(path);
        localStorage.setItem('2048_dqn_epsilon', this.epsilon.toString());
        localStorage.setItem('2048_dqn_trainCount', this.trainCount.toString());
        localStorage.setItem('2048_dqn_stepCount', this.stepCount.toString());
    }

    async loadModel(path = 'indexeddb://2048-dueling-ddqn') {
        try {
            this.policyNet = await tf.loadLayersModel(path);
            this.policyNet.compile({
                optimizer: tf.train.adam(this.learningRate),
                loss: 'meanSquaredError'
            });
            DuelingNetwork.copyWeights(this.policyNet, this.targetNet);

            const savedEpsilon = localStorage.getItem('2048_dqn_epsilon');
            const savedTrainCount = localStorage.getItem('2048_dqn_trainCount');
            const savedStepCount = localStorage.getItem('2048_dqn_stepCount');

            if (savedEpsilon) this.epsilon = parseFloat(savedEpsilon);
            if (savedTrainCount) this.trainCount = parseInt(savedTrainCount);
            if (savedStepCount) this.stepCount = parseInt(savedStepCount);

            return true;
        } catch (e) {
            console.warn('No saved model found, starting fresh:', e.message);
            return false;
        }
    }

    async exportModel() {
        await this.policyNet.save('downloads://2048-dueling-ddqn');
    }

    dispose() {
        this.policyNet.dispose();
        this.targetNet.dispose();
    }
}
