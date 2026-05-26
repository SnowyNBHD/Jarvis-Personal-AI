import sys
import os
import spotipy
from spotipy.oauth2 import SpotifyOAuth

def create_spotify_client():
    """Create Spotify client with proper error handling"""
    try:
        # Check if we have cached tokens
        cache_path = ".spotify_cache"
        
        # Check if cache file exists and is valid
        if os.path.exists(cache_path):
            try:
                sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
                    client_id="",
                    client_secret="",
                    redirect_uri="http://127.0.0.1:8888/callback",
                    scope="user-modify-playback-state user-read-playback-state",
                    cache_path=cache_path
                ))
                
                # Test the connection
                sp.current_user()
                print("[SUCCESS] Spotify authentication successful")
                return sp
            except Exception as e:
                print(f"[ERROR] Cached authentication failed: {e}")
                print("Removing invalid cache file...")
                if os.path.exists(cache_path):
                    os.remove(cache_path)
        
        # No valid cache, need to authenticate
        print("[AUTH] Spotify authentication required")
        print("Please follow these steps:")
        print("1. Make sure Spotify is running on your computer")
        print("2. Run this script with 'python spotify_control.py auth' to authenticate")
        print("3. Follow the authentication flow in your browser")
        return None
            
    except Exception as e:
        print(f"[ERROR] Error creating Spotify client: {e}")
        return None

# Create the client (will be None if authentication is needed)
sp = create_spotify_client()

# Example commands:
#sp.pause_playback()
#sp.start_playback()
#sp.next_track()
#sp.previous_track()

def handle_command(cmd):
    if not sp:
        print("[ERROR] Spotify client not available. Please check your credentials.")
        return
        
    try:
        if cmd == "pause":
            sp.pause_playback()
            print("[SUCCESS] Music paused")
        elif cmd == "play":
            sp.start_playback()
            print("[SUCCESS] Music resumed")
        elif cmd == "next":
            sp.next_track()
            print("[SUCCESS] Skipped to next track")
        elif cmd == "previous":
            sp.previous_track()
            print("[SUCCESS] Replaying previous track")
        else:
            print("[ERROR] Unknown command. Available commands: pause, play, next, previous")
    except Exception as e:
        print(f"[ERROR] Error executing command '{cmd}': {e}")
        print("This might be due to:")
        print("- No active Spotify session")
        print("- Spotify not running")
        print("- Authentication issues")

def authenticate_spotify():
    """Handle Spotify authentication flow"""
    try:
        print("[AUTH] Starting Spotify authentication...")
        print("This will open your browser for authentication.")
        print("Make sure Spotify is running on your computer.")
        
        cache_path = ".spotify_cache"
        
        # Remove any existing cache
        if os.path.exists(cache_path):
            os.remove(cache_path)
        
        # Create new OAuth manager
        auth_manager = SpotifyOAuth(
            client_id="5cd97f05dc314f109f137b8792f2f155",
            client_secret="0a4de9494f9645b3a0c40b7511abfe50",
            redirect_uri="http://127.0.0.1:8888/callback",
            scope="user-modify-playback-state user-read-playback-state",
            cache_path=cache_path,
            open_browser=True
        )
        
        # This will open browser and handle the flow
        sp = spotipy.Spotify(auth_manager=auth_manager)
        
        # Test the connection
        user = sp.current_user()
        print(f"[SUCCESS] Authentication successful! Welcome, {user['display_name']}")
        return sp
        
    except Exception as e:
        print(f"[ERROR] Authentication failed: {e}")
        print("Please check:")
        print("1. Spotify is running on your computer")
        print("2. Your internet connection")
        print("3. The client_id and client_secret are correct")
        return None

if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == "auth":
            authenticate_spotify()
        else:
            handle_command(sys.argv[1])
    else:
        print("[MUSIC] Spotify Control Script")
        print("Available commands:")
        print("  pause    - Pause music")
        print("  play     - Resume music")
        print("  next     - Skip to next track")
        print("  previous - Replay previous track")
        print("  auth     - Authenticate with Spotify")
        print("\nNote: Run 'python spotify_control.py auth' first to set up authentication")