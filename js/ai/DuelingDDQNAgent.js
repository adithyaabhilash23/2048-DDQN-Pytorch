// ============================================================
// Dueling Double DQN Agent — Optimized
//
// Features:
//   - Dueling Network Architecture (V + A streams)
//   - Double DQN update (decouple action selection / evaluation)
//   - Experience Replay (100k capacity)
//   - Piecewise Linear Epsilon Schedule (per-episode)
//   - Target Network with periodic sync
//   - Batch action selection for parallel environments
//   - Proper tensor disposal via tf.tidy()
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
        this.batchSize = config.batchSize ?? 128;
        this.memoryCapacity = config.memoryCapacity ?? 100000;
        this.targetUpdateFreq = config.targetUpdateFreq ?? 1000;
        this.learningRate = config.learningRate ?? 0.0001;

        // Networks
        this.policyNet = DuelingNetwork.build(this.learningRate);
        this.targetNet = DuelingNetwork.build(this.learningRate);
        DuelingNetwork.copyWeights(this.policyNet, this.targetNet);

        // Replay Memory
        this.memory = new ReplayMemory(this.memoryCapacity);

        // Counters
        this.stepCount = 0;
        this.trainCount = 0;
        this.episodeCount = 0;
        this.lastLoss = 0;

        // Action mapping
        this.actions = ['UP', 'DOWN', 'LEFT', 'RIGHT'];
    }

    // ========================================================
    // STATE REPRESENTATION
    // Convert board grid → flat Float32Array of log2-normalized values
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
    // EPSILON SCHEDULE (Piecewise Linear, per-episode)
    //
    // ep 0:     1.0
    // ep 100:   ~0.95
    // ep 1000:  ~0.9
    // ep 10000: ~0.45
    // ep 30000: 0.05 (minimum)
    // ========================================================
    decayEpsilon() {
        this.episodeCount++;
        const ep = this.episodeCount;

        if (ep <= 100) {
            // Phase 1: 1.0 → 0.95 over first 100 episodes
            this.epsilon = 1.0 - (ep / 100) * 0.05;
        } else if (ep <= 1000) {
            // Phase 2: 0.95 → 0.9 over next 900 episodes
            this.epsilon = 0.95 - ((ep - 100) / 900) * 0.05;
        } else if (ep <= 10000) {
            // Phase 3: 0.9 → 0.45 over next 9000 episodes
            this.epsilon = 0.9 - ((ep - 1000) / 9000) * 0.45;
        } else if (ep <= 30000) {
            // Phase 4: 0.45 → 0.05 over next 20000 episodes
            this.epsilon = 0.45 - ((ep - 10000) / 20000) * 0.4;
        } else {
            this.epsilon = this.epsilonMin;
        }

        // Clamp
        this.epsilon = Math.max(this.epsilonMin, this.epsilon);
    }

    // ========================================================
    // SINGLE ACTION SELECTION (Epsilon-Greedy)
    // ========================================================
    selectAction(state, availableMoves) {
        if (availableMoves.length === 0) return -1;

        // Explore
        if (Math.random() < this.epsilon) {
            return availableMoves[Math.floor(Math.random() * availableMoves.length)];
        }

        // Exploit
        return tf.tidy(() => {
            const input = tf.tensor2d(state, [1, 16]);
            const qValues = this.policyNet.predict(input);
            const qArray = qValues.dataSync();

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
    // BATCH ACTION SELECTION (for parallel environments)
    // Single GPU call for all environments
    // ========================================================
    async selectActionsBatch(statesBatch, availableMovesBatch) {
        const n = statesBatch.length;
        const actions = new Array(n);
        const exploitIndices = [];
        const exploitStates = [];

        // Partition into explore vs exploit
        for (let i = 0; i < n; i++) {
            if (availableMovesBatch[i].length === 0) {
                actions[i] = -1;
                continue;
            }
            if (Math.random() < this.epsilon) {
                const avail = availableMovesBatch[i];
                actions[i] = avail[Math.floor(Math.random() * avail.length)];
            } else {
                exploitIndices.push(i);
                exploitStates.push(statesBatch[i]);
            }
        }

        // Single batched GPU prediction for all exploit actions
        if (exploitStates.length > 0) {
            const qValuesTensor = tf.tidy(() => {
                // Build flat buffer for tensor
                const flat = new Float32Array(exploitStates.length * 16);
                for (let j = 0; j < exploitStates.length; j++) {
                    flat.set(exploitStates[j], j * 16);
                }
                const input = tf.tensor2d(flat, [exploitStates.length, 16]);
                return this.policyNet.predict(input);
            });
            
            // Async download to avoid blocking the main thread
            const qArray = await qValuesTensor.data();
            qValuesTensor.dispose();

            for (let j = 0; j < exploitIndices.length; j++) {
                const idx = exploitIndices[j];
                const avail = availableMovesBatch[idx];
                let bestAction = avail[0];
                let bestQ = -Infinity;
                const offset = j * 4;
                for (const a of avail) {
                    if (qArray[offset + a] > bestQ) {
                        bestQ = qArray[offset + a];
                        bestAction = a;
                    }
                }
                actions[idx] = bestAction;
            }
        }

        return actions;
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
            const input = tf.tensor2d(state, [1, 16]);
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

            return { move: this.actions[bestAction], confidence, reasons };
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
    // Fully wrapped in tf.tidy() for zero memory leaks
    // ========================================================
    async trainStep() {
        if (this.memory.length < this.batchSize) return 0;

        const batch = this.memory.sample(this.batchSize);
        const bs = this.batchSize;

        // Pack into typed arrays for efficient tensor creation
        const statesFlat = new Float32Array(bs * 16);
        const nextStatesFlat = new Float32Array(bs * 16);
        const actionArr = new Int32Array(bs);
        const rewardArr = new Float32Array(bs);
        const doneArr = new Float32Array(bs);

        for (let i = 0; i < bs; i++) {
            statesFlat.set(batch[i].state, i * 16);
            nextStatesFlat.set(batch[i].nextState, i * 16);
            actionArr[i] = batch[i].action;
            rewardArr[i] = batch[i].reward;
            doneArr[i] = batch[i].done ? 1 : 0;
        }

        // Build target tensor inside tf.tidy() using pure tensor ops
        // No CPU/GPU downloads happen here.
        const targetTensor = tf.tidy(() => {
            const statesTensor = tf.tensor2d(statesFlat, [bs, 16]);
            const nextStatesTensor = tf.tensor2d(nextStatesFlat, [bs, 16]);
            const actionTensor = tf.tensor1d(actionArr, 'int32');
            const rewardTensor = tf.tensor1d(rewardArr, 'float32');
            const doneTensor = tf.tensor1d(doneArr, 'float32');

            // Current Q-values from policy network [bs, 4]
            const currentQs = this.policyNet.predict(statesTensor);

            // Double DQN: policy net selects, target net evaluates
            const nextQsPolicy = this.policyNet.predict(nextStatesTensor);
            const nextQsTarget = this.targetNet.predict(nextStatesTensor);

            // Select best action via policy net: argmax over action dimension [bs]
            const bestNextActions = nextQsPolicy.argMax(1);
            
            // Create a one-hot encoding of the best next actions [bs, 4]
            const bestNextActionsOneHot = tf.oneHot(bestNextActions, 4);
            
            // Get the target Q value of the selected best actions [bs]
            const targetQForBestActions = nextQsTarget.mul(bestNextActionsOneHot).sum(1);

            // Calculate target Q value: reward + gamma * targetQForBestActions * (1 - done)
            const targetQ = rewardTensor.add(
                targetQForBestActions.mul(this.gamma).mul(tf.scalar(1).sub(doneTensor))
            ); 

            // Update only the taken actions in currentQs
            const actionOneHot = tf.oneHot(actionTensor, 4); // [bs, 4]
            const targetQExpanded = targetQ.expandDims(1);   // [bs, 1]

            // currentQs * (1 - actionOneHot) + targetQ * actionOneHot
            return currentQs.mul(tf.scalar(1).sub(actionOneHot))
                            .add(targetQExpanded.mul(actionOneHot));
        });

        // Gradient update (async, outside tidy)
        const statesTensor = tf.tensor2d(statesFlat, [bs, 16]);
        const history = await this.policyNet.fit(statesTensor, targetTensor, {
            epochs: 1,
            batchSize: bs,
            verbose: 0
        });

        this.lastLoss = history.history.loss[0];

        // Dispose manually created tensors
        statesTensor.dispose();
        targetTensor.dispose();

        this.trainCount++;

        // Sync target network periodically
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
        localStorage.setItem('2048_dqn_episodeCount', this.episodeCount.toString());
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
            const savedEpisodeCount = localStorage.getItem('2048_dqn_episodeCount');

            if (savedEpsilon) this.epsilon = parseFloat(savedEpsilon);
            if (savedTrainCount) this.trainCount = parseInt(savedTrainCount);
            if (savedStepCount) this.stepCount = parseInt(savedStepCount);
            if (savedEpisodeCount) this.episodeCount = parseInt(savedEpisodeCount);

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
