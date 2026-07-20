"""Generate synthetic training data for ALL 110 ISL words.

IMPORTANT: This creates SYNTHETIC data - each word gets a distinct random pattern 
so the model can learn to classify them. This validates the training pipeline end-to-end
but does NOT reflect real ISL signs. For real-world use, collect actual webcam recordings
via the Data Collection tab.
"""
import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from isl_config import ISL_WORDS, MODEL_CONFIG
from data_manager import DataManager

SEQ_LEN = MODEL_CONFIG["sequence_length"]  # 30 frames
TOTAL_LANDMARKS = 258  # 63 left + 63 right + 132 pose
SAMPLES_PER_WORD = 20


def generate_word_pattern(word_idx: int, seed: int):
    """Generate a distinct synthetic landmark sequence for a given word."""
    rng = np.random.RandomState(seed)
    
    base = np.zeros((SEQ_LEN, TOTAL_LANDMARKS))
    
    # Create HIGHLY distinct signature per word using multiple orthogonal dimensions
    # Word index encoded into hand position, motion frequency, phase, amplitude
    row = word_idx // 11  # 10 rows (0-9)
    col = word_idx % 11    # 11 cols (0-10)
    
    # Distinct base positions per word (grid layout in feature space)
    left_hand_x_base = 0.15 + row * 0.06
    left_hand_y_base = 0.20 + col * 0.05
    right_hand_x_base = 0.55 + col * 0.03
    right_hand_y_base = 0.20 + row * 0.05
    
    # Distinct motion signature per word
    freq_x = 1 + (word_idx % 7)
    freq_y = 1 + ((word_idx // 7) % 5)
    phase = (word_idx * 0.3) % (2 * np.pi)
    amplitude = 0.05 + (word_idx % 5) * 0.02
    
    # LOW noise - patterns must be clearly separable
    NOISE = 0.003
    
    for frame in range(SEQ_LEN):
        t = frame / SEQ_LEN
        motion_x = amplitude * np.sin(2 * np.pi * freq_x * t + phase)
        motion_y = amplitude * np.cos(2 * np.pi * freq_y * t + phase)
        
        # Left hand - each landmark has slight offset from center
        for i in range(21):
            offset_x = (i - 10) * 0.008
            offset_y = ((i % 5) - 2) * 0.008
            base[frame, i * 3] = left_hand_x_base + motion_x + offset_x + rng.uniform(-NOISE, NOISE)
            base[frame, i * 3 + 1] = left_hand_y_base + motion_y + offset_y + rng.uniform(-NOISE, NOISE)
            base[frame, i * 3 + 2] = 0.01 * (word_idx % 3) + rng.uniform(-NOISE, NOISE)
        
        # Right hand
        for i in range(21):
            offset_x = (i - 10) * 0.008
            offset_y = ((i % 5) - 2) * 0.008
            base[frame, 63 + i * 3] = right_hand_x_base - motion_x + offset_x + rng.uniform(-NOISE, NOISE)
            base[frame, 63 + i * 3 + 1] = right_hand_y_base + motion_y + offset_y + rng.uniform(-NOISE, NOISE)
            base[frame, 63 + i * 3 + 2] = 0.01 * (word_idx % 3) + rng.uniform(-NOISE, NOISE)
        
        # Pose landmarks (mostly static per class but slight class variation)
        for i in range(33):
            base[frame, 126 + i * 4] = 0.5 + (word_idx % 7) * 0.005 + rng.uniform(-NOISE, NOISE)
            base[frame, 126 + i * 4 + 1] = 0.3 + i * 0.02 + rng.uniform(-NOISE, NOISE)
            base[frame, 126 + i * 4 + 2] = 0.01 * (word_idx % 4) + rng.uniform(-NOISE, NOISE)
            base[frame, 126 + i * 4 + 3] = 0.9
    
    return base


def main():
    print(f"Generating synthetic training data for {len(ISL_WORDS)} words...")
    print(f"Samples per word: {SAMPLES_PER_WORD}")
    print(f"Sequence length: {SEQ_LEN}, Features: {TOTAL_LANDMARKS}")
    print()
    
    data_manager = DataManager()
    total_created = 0
    
    for word_idx, word in enumerate(ISL_WORDS):
        # Check existing samples for this word
        existing = data_manager.get_recordings_by_word(word)
        needed = max(0, SAMPLES_PER_WORD - len(existing))
        
        for sample in range(needed):
            seed = word_idx * 1000 + sample
            landmarks = generate_word_pattern(word_idx, seed)
            data_manager.save_recording(word, landmarks)
            total_created += 1
        
        if word_idx % 20 == 0:
            print(f"  [{word_idx + 1}/{len(ISL_WORDS)}] {word}: {len(existing) + needed} samples")
    
    print()
    print(f"✓ Created {total_created} synthetic recordings")
    
    stats = data_manager.get_dataset_statistics()
    print(f"✓ Total recordings: {stats['total_recordings']}")
    print(f"✓ Unique words: {stats['unique_words']}")


if __name__ == "__main__":
    main()
