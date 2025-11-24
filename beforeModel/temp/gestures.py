import math

def is_open_hand(landmarks):
    #finger is extended if fingertip is above pip joint
    #if all fingers are extended → open hand
    #like implementing a classifier where feature="finger joint positions"; decision rule="tip above pip"; class="open hand"
    #low level feature -> high level decision system
    # landmarks is the list of (x, y) coords in pixel space

    # Tip & pip indices for each finger
    finger_tips = [4, 8, 12, 16, 20]
    finger_pips = [3, 6, 10, 14, 18]

    extended_count = 0

    for tip, pip in zip(finger_tips, finger_pips):
        tip_y = landmarks[tip][1]
        pip_y = landmarks[pip][1]

        if tip_y < pip_y:   # fingertip is above pip joint
            extended_count += 1

    # If 4 or 5 fingers are extended → open hand
    return extended_count >= 4

def is_closed_fist(landmarks):
    # Tip & pip indices for each finger
    finger_tips = [4, 8, 12, 16, 20]
    finger_pips = [3, 6, 10, 14, 18]

    wrist_x, wrist_y = landmarks[0]
    
    # --- Rule A: tips below/near pips ---
    folded_count = 0
    for tip, pip in zip(finger_tips, finger_pips):
        tip_y = landmarks[tip][1]
        pip_y = landmarks[pip][1]
        
        if tip_y > pip_y:  # fingertip is BELOW the pip → folded
            folded_count += 1

    # Not enough fingers folded → not a fist
    if folded_count < 4:
        return False

    # --- Rule B: check compactness (distance to wrist) ---
    distances = []
    for tip in finger_tips:
        tx, ty = landmarks[tip]
        dist = math.sqrt((tx - wrist_x)**2 + (ty - wrist_y)**2)
        distances.append(dist)

    avg_dist = sum(distances) / len(distances)

    # Threshold: based on typical hand geometry (empirical but stable)
    return avg_dist < 80  # adjust if needed depending on camera distance