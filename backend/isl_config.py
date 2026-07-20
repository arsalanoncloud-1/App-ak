"""Configuration for ISL Recognition System"""

# 100 ISL Words Vocabulary
ISL_WORDS = [
    # Greetings (10)
    "HELLO", "HI", "GOOD_MORNING", "GOOD_AFTERNOON", "GOOD_EVENING",
    "GOODBYE", "THANK_YOU", "SORRY", "PLEASE", "WELCOME",
    
    # Personal Pronouns (10)
    "I", "YOU", "HE", "SHE", "WE", "THEY", "MY", "YOUR", "OUR", "THEIR",
    
    # Common Verbs (20)
    "GO", "COME", "EAT", "DRINK", "STUDY", "LEARN", "WORK", "READ", "WRITE",
    "SLEEP", "WAKE", "OPEN", "CLOSE", "SIT", "STAND", "WALK", "RUN", "PLAY",
    "BUY", "SELL",
    
    # Daily Objects (10)
    "BOOK", "PEN", "MOBILE", "LAPTOP", "COMPUTER", "BAG", "CHAIR", "TABLE",
    "DOOR", "WINDOW",
    
    # Places (10)
    "HOME", "SCHOOL", "COLLEGE", "OFFICE", "HOSPITAL", "MARKET", "BANK",
    "BUS_STOP", "RAILWAY_STATION", "AIRPORT",
    
    # Food (10)
    "RICE", "WATER", "TEA", "COFFEE", "MILK", "BREAD", "FRUIT", "VEGETABLE",
    "EGG", "CHICKEN",
    
    # Family (10)
    "FATHER", "MOTHER", "BROTHER", "SISTER", "FRIEND", "TEACHER", "STUDENT",
    "DOCTOR", "ENGINEER", "POLICE",
    
    # Questions (7)
    "WHAT", "WHERE", "WHEN", "WHY", "WHO", "WHICH", "HOW",
    
    # Numbers (10)
    "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN",
    
    # Time (3)
    "TODAY", "TOMORROW", "YESTERDAY",
    
    # Miscellaneous (10)
    "YES", "NO", "STOP", "START", "HELP", "WAIT", "FINISH", "AGAIN", "CORRECT", "WRONG"
]

# 50 Predefined ISL Sentences
ISL_SENTENCES = [
    "HELLO HOW ARE YOU",
    "I AM FINE",
    "THANK YOU",
    "PLEASE HELP ME",
    "WHERE IS THE HOSPITAL",
    "I WANT WATER",
    "I AM GOING TO COLLEGE",
    "HE IS READING A BOOK",
    "SHE IS DRINKING TEA",
    "WE ARE STUDYING",
    "OPEN THE DOOR",
    "CLOSE THE WINDOW",
    "I NEED A DOCTOR",
    "MY FATHER IS AT HOME",
    "THE TEACHER IS IN THE CLASSROOM",
    "TODAY IS MONDAY",
    "TOMORROW I WILL GO TO SCHOOL",
    "PLEASE WAIT",
    "I DO NOT UNDERSTAND",
    "CAN YOU HELP ME",
    "GOOD MORNING",
    "GOOD EVENING",
    "WHERE IS MY BAG",
    "I WANT TO EAT",
    "PLEASE COME HERE",
    "I AM GOING TO WORK",
    "SHE IS MY SISTER",
    "HE IS MY BROTHER",
    "THANK YOU VERY MUCH",
    "I AM SORRY",
    "WHERE IS THE MARKET",
    "I WANT TO BUY BREAD",
    "MY MOTHER IS A TEACHER",
    "I AM A STUDENT",
    "PLEASE SIT DOWN",
    "PLEASE STAND UP",
    "I NEED HELP",
    "WHERE IS THE COLLEGE",
    "I AM READING A BOOK",
    "PLEASE OPEN THE WINDOW",
    "I WANT COFFEE",
    "WHERE IS MY MOBILE",
    "I AM GOING HOME",
    "SEE YOU TOMORROW",
    "I AM VERY HAPPY",
    "PLEASE STOP",
    "LET US START",
    "THIS IS CORRECT",
    "THIS IS WRONG",
    "PLEASE TRY AGAIN"
]

# Model Configuration
MODEL_CONFIG = {
    "sequence_length": 30,  # Number of frames per sequence
    "lstm_units": [128, 128],  # Bidirectional LSTM units
    "dropout": 0.3,
    "learning_rate": 0.0005,
    "batch_size": 32,
    "epochs": 100,
    "early_stopping_patience": 15
}

# MediaPipe Configuration
MEDIAPIPE_CONFIG = {
    "min_detection_confidence": 0.5,
    "min_tracking_confidence": 0.5,
    "static_image_mode": False
}

# Landmark indices
LANDMARK_FEATURES = {
    "left_hand": 21 * 3,  # 21 landmarks * (x, y, z)
    "right_hand": 21 * 3,
    "pose": 33 * 4,  # 33 landmarks * (x, y, z, visibility)
    "face": 0  # Optional, not using for now
}

TOTAL_LANDMARKS = sum(LANDMARK_FEATURES.values())
