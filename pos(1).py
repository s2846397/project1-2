import numpy as np
import ballot_data as bd

def positional_voting(ballots, weights):
    """Calculate total points for each candidate using positional voting.
    
    Positional voting assigns points to candidates based on their rank in each ballot,
    where the points are determined by a set of weights corresponding to each preference level.
    For example, in a Borda count system, weights might follow [3, 2, 1] for 3 candidates,
    meaning 1st choice gets 3 points, 2nd gets 2, etc.
    
    Parameters:
        ballots (numpy.ndarray): 2D array of ballots where rows represent individual ballots
                                and columns represent preference levels (0-based index).
                                Each entry is a candidate identifier.
        weights (list or numpy.ndarray): Sequence of weights where the i-th element is the
                                        number of points assigned to a candidate ranked at
                                        the i-th preference level. Must have the same length
                                        as the number of preference levels (ballots.shape[1]).
    
    Returns:
        tuple: Two numpy arrays:
            - First array: Candidate identifiers sorted by their total points in ascending order.
            - Second array: Corresponding total points for each candidate, sorted in ascending order.
    """
    num_candidates = ballots.shape[1]
    candidates = list(range(1, num_candidates + 1))
    total_points = []
    
    # Calculate total points for each candidate
    for candidate in candidates:
        candidate_points = 0
        
        for preference, weight in enumerate(weights):
            selector = bd.ballot_selector(ballots, candidate, preference)
            vote_count = np.sum(selector)
            candidate_points += vote_count * weight
        
        total_points.append(candidate_points)
    
    # Convert to NumPy arrays for sorting
    candidates = np.array(candidates)
    total_points = np.array(total_points)
    
    # Sort by points in ascending order
    sort_indices = np.argsort(total_points)
    candidates = candidates[sort_indices]
    total_points = total_points[sort_indices]
    
    return candidates, total_points