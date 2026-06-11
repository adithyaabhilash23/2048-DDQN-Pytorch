// ============================================================
// Experience Replay Memory
// Stores (state, action, reward, nextState, done) transitions
// Supports uniform random sampling for mini-batch training
// ============================================================

export default class ReplayMemory {
    constructor(capacity = 50000) {
        this.capacity = capacity;
        this.buffer = [];
        this.position = 0;
    }

    push(state, action, reward, nextState, done) {
        const experience = { state, action, reward, nextState, done };

        if (this.buffer.length < this.capacity) {
            this.buffer.push(experience);
        } else {
            this.buffer[this.position] = experience;
        }

        this.position = (this.position + 1) % this.capacity;
    }

    sample(batchSize) {
        const batch = [];
        const len = this.buffer.length;

        for (let i = 0; i < batchSize; i++) {
            const index = Math.floor(Math.random() * len);
            batch.push(this.buffer[index]);
        }

        return batch;
    }

    get length() {
        return this.buffer.length;
    }

    clear() {
        this.buffer = [];
        this.position = 0;
    }
}
