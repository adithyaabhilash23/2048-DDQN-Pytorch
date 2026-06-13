// ============================================================
// Headless Trainer — Optimized for High Throughput
//
// Key optimizations:
//   - Parallel environments (8 simultaneous games)
//   - Batch action selection (single GPU call)
//   - Train every N steps (not every move)
//   - Throttled dashboard updates (every 1s or 100 episodes)
//   - Yield to browser only every N episodes
//   - Per-episode epsilon decay (piecewise linear)
// ============================================================

import GameEngine from '../engine/GameEngine.js';
import DuelingDDQNAgent from './DuelingDDQNAgent.js';

export default class Trainer {
    constructor(agent = null) {
        this.agent = agent || new DuelingDDQNAgent();
        this.running = false;
        this.paused = false;

        // Performance tuning
        this.numParallelEnvs = 8;       // Parallel game environments
        this.trainFrequency = 4;         // Train every N global steps
        this.yieldFrequency = 100;       // Yield to browser every N episodes
        this.dashboardUpdateInterval = 1000; // ms between dashboard updates

        // Training stats
        this.stats = {
            episode: 0,
            totalSteps: 0,
            currentScore: 0,
            avgScore: 0,
            bestScore: 0,
            highestTileEver: 0,
            currentMaxTile: 0,
            epsilon: this.agent.epsilon,
            loss: 0,
            memorySize: 0,
            gamesPerSecond: 0,
            stepsPerSecond: 0,
            recentScores: [],
            recentMaxTiles: [],
            tileDistribution: {},
            actionDistribution: { UP: 0, DOWN: 0, LEFT: 0, RIGHT: 0 },
            gameLengths: { current: 0, max: 0, min: Infinity, total: 0, count: 0 },
            rewards: { sum: 0, count: 0, max: -Infinity, min: Infinity, sumSq: 0 },
            tensorCount: 0,
            startTime: performance.now(),
            elapsedTime: 0
        };

        // Callbacks
        this.onEpisodeEnd = null;
        this.onTrainingEnd = null;

        // Timing
        this._lastTimestamp = 0;
        this._episodesSinceLastMeasure = 0;
        this._lastDashboardUpdate = 0;
        this._pendingDashboardUpdate = false;
    }

    // ========================================================
    // START TRAINING — Parallel Environment Loop
    // ========================================================
    async start(targetEpisodes = 10000) {
        this.running = true;
        this.paused = false;
        this._lastTimestamp = performance.now();
        this._lastDashboardUpdate = performance.now();
        this._episodesSinceLastMeasure = 0;
        this._stepsSinceLastMeasure = 0;

        // Initialize parallel environments
        const envs = [];
        const envStates = [];
        const envStepCounts = [];
        for (let i = 0; i < this.numParallelEnvs; i++) {
            const engine = new GameEngine();
            envs.push(engine);
            envStates.push(this.agent.getState(engine.board));
            envStepCounts.push(0);
        }

        let completedEpisodes = 0;
        let globalStep = 0;
        let accLoss = 0;
        let lossCount = 0;

        while (this.running && completedEpisodes < targetEpisodes) {
            // Pause support
            while (this.paused && this.running) {
                await new Promise(r => setTimeout(r, 100));
            }
            if (!this.running) break;

            // Get available moves for all envs
            const availableMovesBatch = envs.map(e => this.agent.getAvailableMoves(e.board));

            // Batch action selection (single GPU call)
            const actions = await this.agent.selectActionsBatch(envStates, availableMovesBatch);

            // Execute moves in all environments
            for (let i = 0; i < this.numParallelEnvs; i++) {
                if (availableMovesBatch[i].length === 0 || actions[i] === -1) {
                    // Game already over, record and reset
                    this._recordEpisode(envs[i], envStepCounts[i]);
                    completedEpisodes++;
                    envs[i] = new GameEngine();
                    envStates[i] = this.agent.getState(envs[i].board);
                    envStepCounts[i] = 0;
                    continue;
                }

                const direction = this.agent.actions[actions[i]];
                const prevScore = envs[i].getScore();
                const prevMaxTile = envs[i].board.getHighestTile();
                const prevEmpty = envs[i].board.getEmptyCells().length;

                envs[i].move(direction);

                const nextState = this.agent.getState(envs[i].board);
                const done = envs[i].isGameOver();

                // Reward shaping (no hardcoded strategies)
                let reward = 0;
                const scoreGain = envs[i].getScore() - prevScore;
                if (scoreGain > 0) {
                    reward += Math.log2(scoreGain + 1);
                }
                const newMaxTile = envs[i].board.getHighestTile();
                if (newMaxTile > prevMaxTile) {
                    reward += Math.log2(newMaxTile) * 2;
                }
                const newEmpty = envs[i].board.getEmptyCells().length;
                reward += (newEmpty - prevEmpty) * 0.1;
                if (done) {
                    reward -= 10;
                }

                // Reward tracking
                this.stats.rewards.sum += reward;
                this.stats.rewards.sumSq += reward * reward;
                this.stats.rewards.count++;
                if (reward > this.stats.rewards.max) this.stats.rewards.max = reward;
                if (reward < this.stats.rewards.min) this.stats.rewards.min = reward;

                // Action tracking
                this.stats.actionDistribution[direction]++;

                // Store experience
                this.agent.remember(envStates[i], actions[i], reward, nextState, done);
                envStates[i] = nextState;
                envStepCounts[i]++;
                globalStep++;
                this.stats.totalSteps++;
                this._stepsSinceLastMeasure++;

                // If game ended, record stats and reset env
                if (done) {
                    this._recordEpisode(envs[i], envStepCounts[i]);
                    completedEpisodes++;

                    // Decay epsilon per completed episode
                    this.agent.decayEpsilon();

                    envs[i] = new GameEngine();
                    envStates[i] = this.agent.getState(envs[i].board);
                    envStepCounts[i] = 0;
                }
            }

            // Train every N global steps (GPU batch)
            if (globalStep % this.trainFrequency === 0) {
                const loss = await this.agent.trainStep();
                if (loss > 0) {
                    accLoss += loss;
                    lossCount++;
                    this.stats.loss = accLoss / lossCount;
                }
            }

            // Throttled dashboard update
            const now = performance.now();
            if (now - this._lastDashboardUpdate >= this.dashboardUpdateInterval) {
                this._updateTimingStats();
                this.stats.epsilon = this.agent.epsilon;
                this.stats.memorySize = this.agent.memory.length;
                this.stats.tensorCount = tf.memory().numTensors;
                this.stats.elapsedTime = Math.floor((now - this.stats.startTime) / 1000);

                if (this.onEpisodeEnd) {
                    this.onEpisodeEnd({ ...this.stats });
                }

                this._lastDashboardUpdate = now;

                // Reset rolling loss
                accLoss = 0;
                lossCount = 0;
            }

            // Yield to browser periodically
            if (completedEpisodes % this.yieldFrequency === 0) {
                await tf.nextFrame();
            }

            // Persist and auto-save periodically
            if (this.stats.episode > 0 && this.stats.episode % 500 === 0 && !this._pendingDashboardUpdate) {
                this._pendingDashboardUpdate = true;
                this._persistStats();
                if (this.stats.episode % 2000 === 0) {
                    try { await this.agent.saveModel(); } catch (e) { /* silent */ }
                }
                this._pendingDashboardUpdate = false;
            }
        }

        this.running = false;
        this._persistStats();

        if (this.onTrainingEnd) {
            this.onTrainingEnd(this.stats);
        }
    }

    // ========================================================
    // STOP / PAUSE
    // ========================================================
    stop() {
        this.running = false;
    }

    pause() {
        this.paused = true;
    }

    resume() {
        this.paused = false;
    }

    // ========================================================
    // RECORD EPISODE STATS (lightweight, no DOM)
    // ========================================================
    _recordEpisode(engine, stepsTaken) {
        this.stats.episode++;
        const score = engine.getScore();
        const maxTile = engine.board.getHighestTile();

        this.stats.currentScore = score;
        this.stats.currentMaxTile = maxTile;
        
        // Game Lengths
        if (stepsTaken !== undefined) {
            this.stats.gameLengths.current = stepsTaken;
            this.stats.gameLengths.count++;
            this.stats.gameLengths.total += stepsTaken;
            if (stepsTaken > this.stats.gameLengths.max) this.stats.gameLengths.max = stepsTaken;
            if (stepsTaken < this.stats.gameLengths.min) this.stats.gameLengths.min = stepsTaken;
        }

        if (score > this.stats.bestScore) {
            this.stats.bestScore = score;
        }
        if (maxTile > this.stats.highestTileEver) {
            this.stats.highestTileEver = maxTile;
        }

        // Rolling average (last 100)
        this.stats.recentScores.push(score);
        if (this.stats.recentScores.length > 100) {
            this.stats.recentScores.shift();
        }
        this.stats.avgScore = Math.round(
            this.stats.recentScores.reduce((a, b) => a + b, 0) / this.stats.recentScores.length
        );

        // Tile distribution
        const key = maxTile.toString();
        this.stats.tileDistribution[key] = (this.stats.tileDistribution[key] || 0) + 1;

        this._episodesSinceLastMeasure++;
    }

    // ========================================================
    // TIMING
    // ========================================================
    _updateTimingStats() {
        const now = performance.now();
        const elapsed = (now - this._lastTimestamp) / 1000;
        if (elapsed >= 0.5) {
            this.stats.gamesPerSecond = Math.round(this._episodesSinceLastMeasure / elapsed);
            this.stats.stepsPerSecond = Math.round(this._stepsSinceLastMeasure / Math.max(elapsed, 0.001));
            this._lastTimestamp = now;
            this._episodesSinceLastMeasure = 0;
            this._stepsSinceLastMeasure = 0;
        }
    }

    // ========================================================
    // PERSIST STATS TO LOCALSTORAGE
    // ========================================================
    _persistStats() {
        const persistData = {
            episode: this.stats.episode,
            totalSteps: this.stats.totalSteps,
            bestScore: this.stats.bestScore,
            highestTileEver: this.stats.highestTileEver,
            avgScore: this.stats.avgScore,
            tileDistribution: this.stats.tileDistribution
        };
        localStorage.setItem('2048_dqn_training_stats', JSON.stringify(persistData));
    }

    loadPersistedStats() {
        const data = localStorage.getItem('2048_dqn_training_stats');
        if (data) {
            const parsed = JSON.parse(data);
            Object.assign(this.stats, parsed);
        }
    }
}
