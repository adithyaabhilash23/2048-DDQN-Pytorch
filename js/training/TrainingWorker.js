import TrainingDashboard from './TrainingDashboard.js';

export default class TrainingWorker {
    constructor() {
        this.dashboard = new TrainingDashboard('training-dashboard');
        this.dashboard.setBackend('PyTorch API');
        this.dashboard.log('Ready to connect to PyTorch API at localhost:5000...');
        this.pollInterval = null;
        this.isPolling = false;
        
        this._bindEvents();
        // Auto-start polling
        this.startPolling();
    }

    _bindEvents() {
        const on = (id, handler) => {
            const el = document.getElementById(id);
            if (el) el.addEventListener('click', handler);
        };

        on('btn-start-training', () => this.startPolling());
        on('btn-pause-training', () => this.stopPolling());
        on('btn-stop-training', () => this.stopPolling());
    }

    startPolling() {
        if (this.isPolling) return;
        this.isPolling = true;
        this.dashboard.setTrainingState(true);
        this.dashboard.log('Polling API (1s interval)...');
        
        this.pollInterval = setInterval(async () => {
            try {
                const res = await fetch('http://localhost:5000/stats');
                if (res.ok) {
                    const stats = await res.json();
                    this.dashboard.updateStats(stats);
                }
            } catch (e) {
                // Silently handle if API is down
            }
        }, 1000);
    }

    stopPolling() {
        this.isPolling = false;
        this.dashboard.setTrainingState(false);
        if (this.pollInterval) clearInterval(this.pollInterval);
        this.dashboard.log('Polling paused');
    }

    getAgent() {
        // Return a dummy agent since training is not happening in browser anymore
        return {
            getBestMove: () => ({ move: 'UP', confidence: 0, reasons: ['PyTorch mode active (Inference API offline)'] })
        };
    }
}
