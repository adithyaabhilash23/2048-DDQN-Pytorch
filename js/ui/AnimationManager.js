export default class AnimationManager {
    static animateMerge(element) {
        // remove class if it already exists to restart animation
        element.classList.remove('merge-animation');
        
        // trigger reflow
        void element.offsetWidth;
        
        element.classList.add('merge-animation');
    }
}
