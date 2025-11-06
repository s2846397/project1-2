import numpy as np
import ballot_data as bd

def run_election_stv(ballots, seats, display=False):
    """Run a Single Transferable Vote (STV) election to fill multiple seats.
    
    STV is a ranked-choice voting system where voters rank candidates, and surplus votes
    from elected candidates (those exceeding the quota) are transferred to next preferences.
    If no candidate meets the quota, the lowest-performing candidate is eliminated, and
    their votes are transferred. This process continues until all seats are filled.
    
    Parameters:
        ballots (numpy.ndarray): 2D array of ballots (rows=voters, columns=ranked preferences)
        seats (int): Number of seats to fill in the election
        display (bool, optional): If True, prints detailed round-by-round results. Defaults to False.
    
    Returns:
        tuple: Two numpy arrays:
            - First array: Elected candidates in order of election
            - Second array: Eliminated candidates in order of elimination
    """
    num_candidates = ballots.shape[1]
    current_ballots = ballots.copy()
    current_weights = np.ones(len(ballots))  # Start with all ballots having weight 1.0
    elected = []
    eliminated = []
    
    # Calculate the quota (Droop quota)
    quota = len(ballots) // (seats + 1) + 1
    
    if display:
        print(f"STV Election with {seats} seats")
        print(f"Total valid votes: {len(ballots)}")
        print(f"Quota for election: {quota}")
        print("=" * 50)
    
    # Continue until all seats are filled
    while len(elected) < seats and len(elected) + len(eliminated) < num_candidates:
        if display:
            print(f"\nRound {len(elected) + len(eliminated) + 1}:")
            print(f"Elected so far: {elected}")
            print(f"Eliminated so far: {eliminated}")
        
        # Calculate current vote counts with weights
        current_votes = calculate_weighted_votes(current_ballots, current_weights)
        
        if display:
            print("Current vote counts:")
            for candidate, votes in sorted(current_votes.items()):
                if candidate not in elected and candidate not in eliminated:
                    print(f"  Candidate {candidate}: {votes:.3f} votes")
        
        # Check if any candidate meets the quota
        elected_this_round = []
        for candidate in range(1, num_candidates + 1):
            if (candidate not in elected and candidate not in eliminated and 
                current_votes.get(candidate, 0) >= quota):
                elected_this_round.append(candidate)
        
        if elected_this_round:
            # Elect candidates who meet quota
            for candidate in elected_this_round:
                elected.append(candidate)
                if display:
                    print(f"Candidate {candidate} elected with {current_votes[candidate]:.3f} votes!")
                
                # Distribute surplus votes
                surplus = current_votes[candidate] - quota
                if surplus > 0:
                    current_ballots, current_weights = distribute_surplus(
                        current_ballots, current_weights, candidate, surplus, display)
        
        else:
            # No one meets quota, eliminate lowest candidate
            candidate_to_eliminate = find_lowest_candidate(current_votes, elected, eliminated)
            eliminated.append(candidate_to_eliminate)
            
            if display:
                print(f"Eliminating candidate {candidate_to_eliminate} with {current_votes[candidate_to_eliminate]:.3f} votes")
            
            # Distribute eliminated candidate's votes with full weight
            current_ballots, current_weights = distribute_eliminated(
                current_ballots, current_weights, candidate_to_eliminate, display)
    
    if display:
        print("\n" + "=" * 50)
        print(f"FINAL RESULTS:")
        print(f"Elected: {elected}")
        print(f"Eliminated: {eliminated}")
    
    return np.array(elected), np.array(eliminated)

def calculate_weighted_votes(ballots, weights):
    """Calculate weighted first-preference votes for all candidates.
    
    For each candidate, sums the weights of ballots where they are the current first
    preference. This accounts for transferred votes with fractional weights.
    
    Parameters:
        ballots (numpy.ndarray): Current ballot matrix (rows=voters, columns=preferences)
        weights (numpy.ndarray): 1D array of weights for each ballot (length matches num voters)
    
    Returns:
        dict: Mapping from candidate IDs to their total weighted vote counts
    """
    num_candidates = ballots.shape[1]
    vote_counts = {}
    
    for candidate in range(1, num_candidates + 1):
        selector = bd.ballot_selector(ballots, candidate, 0)
        # Sum weights instead of counting ballots
        total_votes = np.sum(weights[selector])
        vote_counts[candidate] = total_votes
    
    return vote_counts

def find_lowest_candidate(vote_counts, elected, eliminated):
    """Identify the candidate with the lowest weighted vote count among active candidates.
    
    Active candidates are those who are neither elected nor eliminated.
    
    Parameters:
        vote_counts (dict): Current weighted vote counts for all candidates
        elected (list): IDs of already elected candidates
        eliminated (list): IDs of already eliminated candidates
    
    Returns:
        int: ID of the lowest-performing active candidate
    """
    available_candidates = [c for c in vote_counts.keys() 
                          if c not in elected and c not in eliminated]
    
    # Find candidate with minimum votes
    min_votes = float('inf')
    lowest_candidate = None
    
    for candidate in available_candidates:
        if vote_counts[candidate] < min_votes:
            min_votes = vote_counts[candidate]
            lowest_candidate = candidate
    
    return lowest_candidate

def distribute_surplus(ballots, weights, elected_candidate, surplus, display=False):
    """Distribute surplus votes from an elected candidate to next preferences.
    
    Calculates a transfer value based on the surplus, updates ballot weights, and shifts
    ballots to their next valid preference (removing the elected candidate).
    
    Parameters:
        ballots (numpy.ndarray): Current ballot matrix
        weights (numpy.ndarray): 1D array of ballot weights
        elected_candidate (int): ID of the candidate whose surplus is being distributed
        surplus (float): Amount of votes exceeding the quota (to be transferred)
        display (bool, optional): If True, prints surplus distribution details. Defaults to False.
    
    Returns:
        tuple: Updated ballots and updated weights after surplus distribution
    """
    # Find ballots that contributed to this candidate's election
    selector = bd.ballot_selector(ballots, elected_candidate, 0)
    contributing_ballots = selector
    
    if not np.any(contributing_ballots):
        return ballots, weights
    
    # Calculate transfer value
    total_votes_for_candidate = np.sum(weights[contributing_ballots])
    transfer_value = surplus / total_votes_for_candidate
    
    if display:
        print(f"  Distributing surplus of {surplus:.3f} from candidate {elected_candidate}")
        print(f"  Transfer value: {transfer_value:.3f}")
    
    # Update weights for contributing ballots
    new_weights = weights.copy()
    new_weights[contributing_ballots] *= transfer_value
    
    # Update ballots to move to next preference
    new_ballots = update_ballots_for_candidate(ballots, elected_candidate)
    
    return new_ballots, new_weights

def distribute_eliminated(ballots, weights, eliminated_candidate, display=False):
    """Distribute votes from an eliminated candidate to their next preferences.
    
    Transfers all votes (with original weights) from ballots where the eliminated candidate
    was the current first preference, shifting those ballots to their next valid preference.
    
    Parameters:
        ballots (numpy.ndarray): Current ballot matrix
        weights (numpy.ndarray): 1D array of ballot weights
        eliminated_candidate (int): ID of the eliminated candidate
        display (bool, optional): If True, prints elimination distribution details. Defaults to False.
    
    Returns:
        tuple: Updated ballots and unchanged weights after distribution
    """
    # Find ballots that had this candidate as first preference
    selector = bd.ballot_selector(ballots, eliminated_candidate, 0)
    
    if display:
        print(f"  Distributing {np.sum(weights[selector]):.3f} votes from eliminated candidate {eliminated_candidate}")
    
    # Update ballots to move to next preference (weights remain the same for elimination)
    new_ballots = update_ballots_for_candidate(ballots, eliminated_candidate)
    
    return new_ballots, weights

def update_ballots_for_candidate(ballots, candidate):
    """Update ballots by removing a specified candidate and shifting subsequent preferences.
    
    For each ballot containing the candidate, removes their position and shifts all higher
    preferences up by one. The last position is set to 0 to indicate an empty slot.
    
    Parameters:
        ballots (numpy.ndarray): Current ballot matrix
        candidate (int): ID of the candidate to remove from ballots
    
    Returns:
        numpy.ndarray: Updated ballot matrix with the candidate removed
    """
    new_ballots = ballots.copy()
    
    for i in range(len(new_ballots)):
        ballot = new_ballots[i]
        positions = np.where(ballot == candidate)[0]
        
        if len(positions) > 0:
            pos = positions[0]
            if pos < len(ballot) - 1:
                new_ballots[i, pos:-1] = ballot[pos + 1:]
                new_ballots[i, -1] = 0
            elif pos == len(ballot) - 1:
                new_ballots[i, pos] = 0
    
    return new_ballots