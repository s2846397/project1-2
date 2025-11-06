import numpy as np
def generate_ballots(num_voters, num_candidates, random_state=None):
    """Generate random ballot data for testing.

    Parameters:
        num_voters (int): Number of voters (ballots).
        num_candidates (int): Number of candidates.
        random_state (int, optional): Random seed for reproducibility. Defaults to None.

    Returns:
        numpy.ndarray: 2D array of ballots, where each row is a ballot with ranked candidate IDs.
    """
    rng = np.random.RandomState(random_state)
    ballots = np.zeros((num_voters, num_candidates), dtype=int)
    for i in range(num_voters):
        ballots[i] = rng.permutation(num_candidates) + 1  # Candidates are 1-based
    return ballots

def count_votes(ballots, preference=0, sort_by='count'):
    """Count votes for each candidate at a specified preference level.

    Parameters:
        ballots (numpy.ndarray): 2D array of ballots (rows=voters, columns=preferences).
        preference (int, optional): 0-based index of the preference level to count. Defaults to 0.
        sort_by (str, optional): Sorting criterion; only 'count' is supported (sorts by vote count ascending). Defaults to 'count'.

    Returns:
        tuple: Two numpy arrays:
            - Candidates: Sorted candidate IDs.
            - Counts: Corresponding vote counts.
    Examples
    --------
    >>> ballots = np.array([[1, 2, 3], [1, 3, 2], [2, 1, 3]])
    >>> candidates, counts = count_votes(ballots)
    >>> print(candidates, counts)
    [3 2 1] [0 1 2]
    """
    num_candidates = ballots.shape[1]
    candidates = list(range(1, num_candidates + 1))
    vote_counts = []
    
    for candidate in candidates:
        selector = ballot_selector(ballots, candidate, preference)
        count = np.sum(selector)
        vote_counts.append(count)
    
    candidates = np.array(candidates)
    vote_counts = np.array(vote_counts)
    
    if sort_by == 'count':
        sort_indices = np.argsort(vote_counts)
        candidates = candidates[sort_indices]
        vote_counts = vote_counts[sort_indices]
    
    return candidates, vote_counts

def ballot_selector(ballots, candidate, preference=0):
    """Create a boolean mask for ballots where a candidate is at a specified preference.

    Parameters:
        ballots (numpy.ndarray): 2D array of ballots (rows=voters, columns=preferences).
        candidate (int): Candidate ID to check.
        preference (int, optional): 0-based index of the preference level. Defaults to 0.

    Returns:
        numpy.ndarray: 1D boolean array (True where the candidate matches the preference).
    """
    return ballots[:, preference] == candidate