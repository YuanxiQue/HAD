
import random

def generate_5_fold_indices(all_indices, s = 0):
    """
    Divide the given list of indices into 5 folds for cross-validation.
    Each fold generates a tuple of (train_indices, val_indices, test_indices).

    :param all_indices: List of indices to be divided into folds.
    :return: A list of tuples, each containing (train_indices, val_indices, test_indices).
    """
    num_samples = len(all_indices)
    fold_size = num_samples // 5
    folds = []
    
    for i in range(5):
        start = i * fold_size
        end = start + fold_size if i < 4 else num_samples  
        folds.append(all_indices[start:end])
    
    results = []
    
    for i in range(5):
        val_indices = folds[i]
        test_indices = folds[(i + 1) % 5]
        train_indices = []
        
        for j in range(5):
            if j != i and j != (i + 1) % 5:
                train_indices.extend(folds[j])
        random.seed(s)
        random.shuffle(train_indices)
        random.shuffle(val_indices)
        random.shuffle(test_indices)
        results.append((train_indices, val_indices, test_indices))
    
    return results