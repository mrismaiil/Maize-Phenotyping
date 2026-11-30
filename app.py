def extract_features(img_array):
    img = cv2.resize(img_array, (256, 256))
    
    # 1. Convert to HSV to find red/purple pixels (the sheath)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Red exists in two ranges in HSV
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([160, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = mask1 + mask2
    
    # 2. Find the largest red contour (the sheath)
    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        largest_red = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_red)
        # Crop the sheath region (with a small margin)
        pad = 10
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
        img = img[y1:y2, x1:x2]
    
    # 3. Now extract features from the cropped sheath image
    img = cv2.resize(img, (256, 256))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return np.zeros(50)
        
    largest = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest)
    perimeter = cv2.arcLength(largest, True)
    circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
    x, y, w, h = cv2.boundingRect(largest)
    aspect_ratio = w / h if h != 0 else 0
    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area != 0 else 0
    
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [largest], -1, 255, -1)
    
    leaf_rgb = cv2.mean(img, mask=mask)[:3]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv_leaf = cv2.mean(hsv, mask=mask)[:3]
    lab_leaf = cv2.mean(lab, mask=mask)[:3]
    
    features = []
    features.extend([area, perimeter, circularity, aspect_ratio, solidity, len(contours)])
    features.extend(leaf_rgb)
    features.extend(hsv_leaf)
    features.extend(lab_leaf)
    
    for i in range(3):
        channel_pixels = img[:, :, i][mask == 255]
        if len(channel_pixels) > 0:
            features.extend([np.percentile(channel_pixels, 25), np.percentile(channel_pixels, 50), np.percentile(channel_pixels, 75)])
        else:
            features.extend([0, 0, 0])
            
    for i in range(3):
        hist = cv2.calcHist([img], [i], mask, [8], [0, 256]).flatten()
        total = np.sum(hist)
        features.extend(hist / total if total > 0 else hist)
        
    features.append(lab_leaf[1])
    features = np.pad(features, (0, max(0, 50 - len(features))), 'constant', constant_values=0)
    
    return features[:50]
