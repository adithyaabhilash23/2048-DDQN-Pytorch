// ============================================================
// Training Worker (Orchestrator)
//
// Manages the async training loop on the main thread while
// keeping the UI responsive via tf.nextFrame() yields.
//
// NOTE: TensorFlow.js requires WebGL context which is only
// available on the main thread. We use tf.nextFrame() to yield
// back to the browser's event loop after each episode, keeping
// the UI responsive while still leveraging GPU acceleration.
// ============================================================

import Trainer from '../ai/Trainer.js';
import DuelingDDQNAgent from '../ai/DuelingDDQNAgent.js';
import Evaluation from '../ai/Evaluation.js';
import TrainingDashboard from './TrainingDashboard.js';

export default class TrainingWorker {
    constructor() {
        this.agent = new DuelingDDQNAgent();
        this.trainer = new Trainer(this.agent);
        this.dashboard = new TrainingDashboard('training-dashboard');

        this._bindEvents();
        this._initBackend();
    }

    // ========================================================
    // INITIALIZE TF.JS BACKEND
    // ========================================================
    async _initBackend() {
        try {
            await tf.setBackend('webgl');
            await tf.ready();
            const backend = tf.getBackend();
            this.dashboard.setBackend(backend.toUpperCase());
            this.dashboard.log(`TensorFlow.js ready — Backend: ${backend}`);
            this.dashboard.log(`GPU: ${tf.env().get('WEBGL_VERSION') || 'N/A'}`);
        } catch (e) {
            console.warn('WebGL not available, falling back to CPU:', e);
            await tf.setBackend('cpu');
            await tf.ready();
            this.dashboard.setBackend('CPU');
            this.dashboard.log('⚠ WebGL unavailable, using CPU backend');
        }

        // Try loading a previously saved model
        const loaded = await this.agent.loadModel();
        if (loaded) {
            this.trainer.loadPersistedStats();
            this.dashboard.log(`✓ Loaded saved model (ε=${this.agent.epsilon.toFixed(4)}, steps=${this.agent.trainCount})`);
        } else {
            this.dashboard.log('Starting with fresh model');
        }
    }

    // ========================================================
    // BIND DASHBOARD BUTTON EVENTS
    // ========================================================
    _bindEvents() {
        const on = (id, handler) => {
            const el = document.getElementById(id);
            if (el) el.addEventListener('click', handler);
        };

        on('btn-start-training', () => this.startTraining());
        on('btn-pause-training', () => this.pauseTraining());
        on('btn-stop-training', () => this.stopTraining());
        on('btn-save-model', () => this.saveModel());
        on('btn-load-model', () => this.loadModel());
        on('btn-export-model', () => this.exportModel());
        on('btn-evaluate', () => this.evaluate());

        // Wire up trainer callbacks
        this.trainer.onEpisodeEnd = (stats) => {
            this.dashboard.updateStats(stats);
        };

        this.trainer.onTrainingEnd = (stats) => {
            this.dashboard.setTrainingState(false);
            this.dashboard.log(`Training complete — ${stats.episode} episodes, Best: ${stats.bestScore}, Tile: ${stats.highestTileEver}`);
        };
    }

    // ========================================================
    // TRAINING CONTROLS
    // ========================================================
    async startTraining() {
        const episodeInput = document.getElementById('training-episodes');
        const episodes = episodeInput ? parseInt(episodeInput.value) || 10000 : 10000;

        this.dashboard.setTrainingState(true);
        this.dashboard.log(`Starting training for ${episodes.toLocaleString()} episodes...`);

        await this.trainer.start(episodes);
    }

    pauseTraining() {
        if (this.trainer.paused) {
            this.trainer.resume();
            this.dashboard.log('Training resumed');
            const btn = document.getElementById('btn-pause-training');
            if (btn) btn.textContent = '⏸ Pause';
        } else {
            this.trainer.pause();
            this.dashboard.log('Training paused');
            const btn = document.getElementById('btn-pause-training');
            if (btn) btn.textContent = '▶ Resume';
        }
    }

    stopTraining() {
        this.trainer.stop();
        this.dashboard.setTrainingState(false);
        this.dashboard.log('Training stopped');
    }

    // ========================================================
    // MODEL MANAGEMENT
    // ========================================================
    async saveModel() {
        try {
            await this.agent.saveModel();
            this.dashboard.log('✓ Model saved to IndexedDB');
        } catch (e) {
            this.dashboard.log(`✗ Save failed: ${e.message}`);
        }
    }

    async loadModel() {
        try {
            const loaded = await this.agent.loadModel();
            if (loaded) {
                this.trainer.loadPersistedStats();
                this.dashboard.log(`✓ Model loaded (ε=${this.agent.epsilon.toFixed(4)})`);
            } else {
                this.dashboard.log('No saved model found');
            }
        } catch (e) {
            this.dashboard.log(`✗ Load failed: ${e.message}`);
        }
    }

    async exportModel() {
        try {
            await this.agent.exportModel();
            this.dashboard.log('✓ Model exported as download');
        } catch (e) {
            this.dashboard.log(`✗ Export failed: ${e.message}`);
        }
    }

    // ========================================================
    // EVALUATION
    // ========================================================
    async evaluate() {
        this.dashboard.log('Running evaluation (100 games, ε=0)...');

        const results = await Evaluation.run(this.agent, 100, (info) => {
            if (info.game % 10 === 0) {
                this.dashboard.log(`  Eval game ${info.game}/${info.total}: score=${info.score}, tile=${info.maxTile}`);
            }
        });

        this.dashboard.showEvalResults(results);
        this.dashboard.log(`Evaluation complete — Avg: ${results.avgScore}, Best: ${results.bestScore}, Tile: ${results.highestTile}`);
    }

    // ========================================================
    // PUBLIC: Get agent for game integration
    // ========================================================
    getAgent() {
        return this.agent;
    }
}
