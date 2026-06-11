// ============================================================
// Headless Trainer
// Runs the DQN training loop at maximum speed without rendering.
// Uses the existing GameEngine as the RL environment.
// ============================================================

import GameEngine from '../engine/GameEngine.js';
import DuelingDDQNAgent from './DuelingDDQNAgent.js';

export default class Trainer {
    constructor(agent = null) {
        this.agent = agent || new DuelingDDQNAgent();
        this.running = false;
        this.paused = false;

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
            recentScores: [],     // last 100 scores for averaging
            recentMaxTiles: [],   // last 100 max tiles
            tileDistribution: {}  // how often each max tile is reached
        };

        // Callbacks
        this.onEpisodeEnd = null;
        this.onTrainingEnd = null;
        this.onStatsUpdate = null;

        // Timing
        this._lastTimestamp = 0;
        this._episodesSinceLastMeasure = 0;
    }

    // ========================================================
    // START TRAINING
    // ========================================================
    async start(targetEpisodes = 10000) {
        this.running = true;
        this.paused = false;
        this._lastTimestamp = performance.now();
        this._episodesSinceLastMeasure = 0;

        for (let ep = 0; ep < targetEpisodes && this.running; ep++) {
            // Pause support
            while (this.paused && this.running) {
                await new Promise(r => setTimeout(r, 100));
            }
            if (!this.running) break;

            await this._runEpisode();

            // Yield to browser every episode to keep UI responsive
            if (ep % 1 === 0) {
                await tf.nextFrame();
            }
        }

        this.running = false;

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
    // RUN A SINGLE EPISODE
    // ========================================================
    async _runEpisode() {
        const engine = new GameEngine();
        let state = this.agent.getState(engine.board);
        let done = false;
        let episodeSteps = 0;
        let episodeLoss = 0;
        let trainSteps = 0;

        while (!done) {
            const available = this.agent.getAvailableMoves(engine.board);

            if (available.length === 0) {
                done = true;
                break;
            }

            // Select action
            const action = this.agent.selectAction(state, available);
            const direction = this.agent.actions[action];

            // Execute move
            const prevScore = engine.getScore();
            const prevMaxTile = engine.board.getHighestTile();
            const prevEmpty = engine.board.getEmptyCells().length;

            engine.move(direction);

            const nextState = this.agent.getState(engine.board);
            done = engine.isGameOver();

            // Reward shaping (no hardcoded strategies)
            let reward = 0;

            // Reward from score gain (merges)
            const scoreGain = engine.getScore() - prevScore;
            if (scoreGain > 0) {
                reward += Math.log2(scoreGain + 1);
            }

            // Reward for reaching a new highest tile
            const newMaxTile = engine.board.getHighestTile();
            if (newMaxTile > prevMaxTile) {
                reward += Math.log2(newMaxTile) * 2;
            }

            // Small reward for maintaining empty cells
            const newEmpty = engine.board.getEmptyCells().length;
            reward += (newEmpty - prevEmpty) * 0.1;

            // Heavy penalty for dying
            if (done) {
                reward -= 10;
            }

            // Store experience
            this.agent.remember(state, action, reward, nextState, done);

            // Train
            const loss = await this.agent.trainStep();
            if (loss > 0) {
                episodeLoss += loss;
                trainSteps++;
            }

            state = nextState;
            episodeSteps++;
            this.stats.totalSteps++;
        }

        // Update statistics
        this.stats.episode++;
        this.stats.currentScore = engine.getScore();
        this.stats.currentMaxTile = engine.board.getHighestTile();
        this.stats.epsilon = this.agent.epsilon;
        this.stats.loss = trainSteps > 0 ? episodeLoss / trainSteps : 0;
        this.stats.memorySize = this.agent.memory.length;

        if (engine.getScore() > this.stats.bestScore) {
            this.stats.bestScore = engine.getScore();
        }
        if (engine.board.getHighestTile() > this.stats.highestTileEver) {
            this.stats.highestTileEver = engine.board.getHighestTile();
        }

        // Track recent scores for averaging
        this.stats.recentScores.push(engine.getScore());
        if (this.stats.recentScores.length > 100) {
            this.stats.recentScores.shift();
        }
        this.stats.avgScore = Math.round(
            this.stats.recentScores.reduce((a, b) => a + b, 0) / this.stats.recentScores.length
        );

        // Track max tile distribution
        const maxTileKey = engine.board.getHighestTile().toString();
        this.stats.tileDistribution[maxTileKey] = (this.stats.tileDistribution[maxTileKey] || 0) + 1;

        // Games per second
        this._episodesSinceLastMeasure++;
        const now = performance.now();
        const elapsed = (now - this._lastTimestamp) / 1000;
        if (elapsed >= 1) {
            this.stats.gamesPerSecond = Math.round(this._episodesSinceLastMeasure / elapsed);
            this._lastTimestamp = now;
            this._episodesSinceLastMeasure = 0;
        }

        // Persist to localStorage periodically
        if (this.stats.episode % 100 === 0) {
            this._persistStats();
        }

        // Callbacks
        if (this.onEpisodeEnd) {
            this.onEpisodeEnd({ ...this.stats });
        }

        // Auto-save model every 1000 episodes
        if (this.stats.episode % 1000 === 0) {
            try {
                await this.agent.saveModel();
            } catch (e) {
                console.warn('Auto-save failed:', e.message);
            }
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
