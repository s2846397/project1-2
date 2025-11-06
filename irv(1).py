import numpy as np
import ballot_data as bd
def update_ballots(ballots, to_eliminate):
    """Update ballots by removing an eliminated candidate and shifting preferences.
    
    When a candidate is eliminated, their position in each ballot is removed, and all
    subsequent preferences are shifted up by one position. The last position is set to 0
    to indicate an empty slot.
    
    Parameters:
        ballots (numpy.ndarray): 2D array of ballots (rows=ballots, columns=preferences)
        to_eliminate (int): Candidate identifier to be removed from ballots
        
    Returns:
        numpy.ndarray: Updated ballot matrix with eliminated candidate removed
    """
    updated_ballots = ballots.copy()
    
    # Iterate through each ballot
    for i in range(len(updated_ballots)):
        ballot = updated_ballots[i]
        
        positions = np.where(ballot == to_eliminate)[0]
        
        if len(positions) > 0:
            # Candidate found in this ballot
            pos = positions[0]
            
            if pos < len(ballot) - 1:
                updated_ballots[i, pos:-1] = ballot[pos + 1:]
                updated_ballots[i, -1] = 0  # Set last position to 0
            
            elif pos == len(ballot) - 1:
                updated_ballots[i, pos] = 0
    
    return updated_ballots
def vote_transfers(previous_ballots, updated_ballots):
    """Calculate vote transfers between ballot versions after elimination.
    
    Computes the difference in first-preference votes for each candidate between
    the original and updated ballots, plus the number of ballots that became invalid
    (first preference set to 0) after the update.
    
    Parameters:
        previous_ballots (numpy.ndarray): Ballot matrix before elimination
        updated_ballots (numpy.ndarray): Ballot matrix after elimination
        
    Returns:
        tuple: Three elements:
            - numpy.ndarray: Candidate identifiers
            - numpy.ndarray: Vote difference (updated count - previous count) for each candidate
            - int: Number of discarded ballots (first preference became 0)
    """

    num_candidates = previous_ballots.shape[1]
    candidates = list(range(1, num_candidates + 1))
    vote_diffs = []
    
    # Calculate first-preference vote differences for each candidate
    for candidate in candidates:
        prev_selector = bd.ballot_selector(previous_ballots, candidate, 0)
        updated_selector = bd.ballot_selector(updated_ballots, candidate, 0)
        
        prev_count = np.sum(prev_selector)
        updated_count = np.sum(updated_selector)
        
        vote_diffs.append(updated_count - prev_count)
    
    # Calculate discarded ballots (ballots that became all zeros in first preference)
    discarded_diff = 0
    for i in range(len(previous_ballots)):
        prev_first_pref = previous_ballots[i, 0]
        updated_first_pref = updated_ballots[i, 0]
        
        if prev_first_pref != 0 and updated_first_pref == 0:
            discarded_diff += 1
    
    return np.array(candidates), np.array(vote_diffs), discarded_diff
def eliminate_next(ballots):
    """Determine the next candidate to eliminate based on preference counts.
    
    First checks first-preference votes to find the candidate with the minimum. If tied,
    uses successive preference levels to break ties. If still tied, eliminates the candidate
    with the smallest identifier.
    
    Parameters:
        ballots (numpy.ndarray): Current ballot matrix
        
    Returns:
        int: Identifier of the candidate to eliminate next
    """

    num_candidates = ballots.shape[1]
    
    # Get first preference counts for all candidates
    candidates, first_pref_counts = bd.count_votes(ballots, preference=0, sort_by='candidate')
    
    # Find the minimum first preference count
    min_first_pref = np.min(first_pref_counts)
    
    # Find all candidates with the minimum first preference count
    min_candidates = candidates[first_pref_counts == min_first_pref]
    
    # If only one candidate has the minimum, eliminate them
    if len(min_candidates) == 1:
        return min_candidates[0]
    
    # Tie-breaking: Compare successive preference levels
    for preference_level in range(1, num_candidates):
        # Get counts for current preference level for tied candidates
        tied_candidate_counts = []
        for candidate in min_candidates:
            selector = bd.ballot_selector(ballots, candidate, preference_level)
            count = np.sum(selector)
            tied_candidate_counts.append(count)
        
        tied_candidate_counts = np.array(tied_candidate_counts)
        
        # Find the minimum count at this preference level
        min_count_at_level = np.min(tied_candidate_counts)
        
        # Find candidates with this minimum count
        still_tied = min_candidates[tied_candidate_counts == min_count_at_level]
        
        # If we've broken the tie, eliminate the candidate with fewest votes at this level
        if len(still_tied) < len(min_candidates):
            if len(still_tied) == 1:
                return still_tied[0]
            else:
                # Continue with the still tied candidates
                min_candidates = still_tied
    return np.min(min_candidates)
def run_election(ballots, display=False):
    """Run a full ranked-choice election and determine the winner.
    
    Iteratively eliminates the weakest candidate (based on current preferences) until
    only one candidate remains. Optionally displays round-by-round results including
    vote counts, eliminations, and vote transfers.
    
    Parameters:
        ballots (numpy.ndarray): 2D array of ballots (rows=voters, columns=ranked preferences)
        display (bool, optional): If True, prints detailed round information. Defaults to False.
        
    Returns:
        tuple: Two elements:
            - int: Identifier of the winning candidate
            - list: Order of eliminated candidates (earliest to latest)
    """
    num_candidates = ballots.shape[1]
    current_ballots = ballots.copy()
    eliminated = []
    
    # Continue until only one candidate remains
    while len(eliminated) < num_candidates - 1:
        candidate_to_eliminate = eliminate_next(current_ballots)
        
        if display:
            candidates, first_pref_counts = bd.count_votes(current_ballots, preference=0, sort_by='candidate')
            print(f"Round {len(eliminated) + 1}:")
            print(f"First preference counts: {dict(zip(candidates, first_pref_counts))}")
            print(f"Eliminating candidate {candidate_to_eliminate}")
        
        previous_ballots = current_ballots.copy()
        current_ballots = update_ballots(current_ballots, candidate_to_eliminate)
        
        if display:
            candidates, vote_diffs, discarded = vote_transfers(previous_ballots, current_ballots)
            print(f"Vote transfers: {dict(zip(candidates, vote_diffs))}")
            if discarded > 0:
                print(f"Discarded ballots: {discarded}")
            print("-" * 40)
        
        eliminated.append(candidate_to_eliminate)
    
    remaining_candidates = [c for c in range(1, num_candidates + 1) if c not in eliminated]
    winner = remaining_candidates[0]
    
    if display:
        print(f"Winner: Candidate {winner}")
    
    return winner, eliminated