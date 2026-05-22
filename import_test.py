import importlib, sys
try:
    cv2 = importlib.import_module('cv2')
    mp = importlib.import_module('mediapipe')
    print('cv2', getattr(cv2, '__version__', 'unknown'))
    print('mediapipe', getattr(mp, '__version__', 'unknown'))
except Exception as e:
    print('IMPORT_ERROR', type(e).__name__, e)
    sys.exit(2)
