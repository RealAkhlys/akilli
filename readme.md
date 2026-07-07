# akilli ai work companion
* it can watch all you actions if needed, it can not perform any action yet.

* just run the gui.py or main.py to start.

* changable parameters are:

    ```py
    DEBUG = False
    X_SECONDS = 2.0
    HASH_THRESHOLD = 2
    BASE_DIR = os.getcwd()

    # Storage Cleanup Settings
    MAX_TOTAL_STORAGE_MB = 1000  # Max size of ALL sessions combined (~1 GB)
    MAX_SESSION_AGE_DAYS = 7     # Automatically delete sessions older than 7 days

    # Captioning Settings
    CAPTION_MIN_INTERVAL_SECONDS = 20  # don't caption heartbeat frames more often than this
    ```

* with the new update:
  * gui added
  * logic changed. now pictures are shortly labeled after a screenshot.