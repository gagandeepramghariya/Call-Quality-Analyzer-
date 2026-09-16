import numpy as np  
import pandas as pd  
import yt_dlp
import librosa  
from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer  
import torch  
from google.colab import files  
import wave  
import contextlib  
import nltk  
from nltk.tokenize import sent_tokenize  
import whisper  
import os  
import re  

# Download NLTK data with explicit path
nltk.download('punkt', download_dir='/usr/local/share/nltk_data') # Downloads the 'punkt' tokenizer models for NLTK
os.environ['NLTK_DATA'] = '/usr/local/share/nltk_data' # Sets the NLTK data environment variable to the download directory

# Define the CallAnalyzer class
class CallAnalyzer:
    # Constructor for the CallAnalyzer class
    def __init__(self, youtube_url):
        # Initialize instance variables
        self.youtube_url = youtube_url.strip().strip("'") # Stores and cleans the YouTube URL
        self.audio_path = 'call_audio.wav' # Sets the default path for the downloaded audio file

        # Initialize sentiment analysis with explicit model loading
        model_name = "distilbert-base-uncased-finetuned-sst-2-english" # Defines the name of the pre-trained sentiment analysis model
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name) # Loads the pre-trained model for sequence classification
        self.tokenizer = AutoTokenizer.from_pretrained(model_name) # Loads the tokenizer for the pre-trained model
        self.sentiment_analyzer = pipeline('sentiment-analysis', # Creates a sentiment analysis pipeline
                                         model=self.model, # Specifies the loaded model for the pipeline
                                         tokenizer=self.tokenizer) # Specifies the loaded tokenizer for the pipeline

        # Initialize Whisper model
        self.whisper_model = whisper.load_model('base') # Loads the base Whisper model for speech-to-text transcription

    # Method to download audio from a YouTube URL
    def download_audio(self):
        """Download audio from YouTube URL using yt-dlp"""
        try:
            # Define options for yt-dlp
            ydl_opts = {
                'format': 'bestaudio/best', # Specifies to download the best audio format
                'postprocessors': [{ # Defines post-processing steps
                    'key': 'FFmpegExtractAudio', # Uses FFmpeg to extract audio
                    'preferredcodec': 'wav', # Specifies the preferred audio codec as WAV
                }],
                'outtmpl': 'call_audio', # Sets the output file template
            }

            # Use yt-dlp to download the audio
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([self.youtube_url]) # Downloads the audio from the specified YouTube URL

            # Rename the output file if necessary
            if os.path.exists('call_audio.wav'): # Checks if the output file already has the .wav extension
                return True # Returns True if the file exists with the correct extension
            elif os.path.exists('call_audio'): # Checks if the output file exists without the .wav extension
                os.rename('call_audio', 'call_audio.wav') # Renames the file to add the .wav extension
                return True # Returns True after renaming the file
            return False # Returns False if the file does not exist after download
        except Exception as e:
            print(f"Error downloading audio: {str(e)}") # Prints an error message if downloading fails
            return False # Returns False if an error occurs during download

    # Method to process the downloaded audio and transcribe it
    def process_audio(self):
        """Process audio and transcribe using Whisper"""
        try:
            # Load audio file using librosa
            audio, sr = librosa.load(self.audio_path) # Loads the audio file and gets the audio time series and sampling rate

            # Use Whisper for transcription with timestamps
            result = self.whisper_model.transcribe(self.audio_path, verbose=True) # Transcribes the audio using the Whisper model

            return result, audio, sr # Returns the transcription result, audio time series, and sampling rate
        except Exception as e:
            print(f"Error processing audio: {str(e)}") # Prints an error message if audio processing fails
            return None, None, None # Returns None values if an error occurs

    # Method to calculate the approximate talk time ratio
    def calculate_talk_ratio(self, audio, sr):
        """Calculate approximate talk time ratio based on voice activity"""
        try:
            # Using librosa's voice activity detection
            intervals = librosa.effects.split(audio, top_db=20) # Splits the audio into intervals based on voice activity
            total_speech = sum(i[1] - i[0] for i in intervals) / sr # Calculates the total duration of speech in seconds
            total_time = len(audio) / sr # Calculates the total duration of the audio in seconds

            # Estimate speaker ratios based on energy levels (simplified estimation)
            speech_ratio = total_speech / total_time * 100 # Calculates the percentage of speech in the audio

            return {
                'speaker_1': speech_ratio * 0.6,  # Estimated sales rep talk time (assuming 60% for speaker 1)
                'speaker_2': speech_ratio * 0.4   # Estimated customer talk time (assuming 40% for speaker 2)
            } # Returns a dictionary with estimated talk time ratios for two speakers
        except Exception as e:
            print(f"Error calculating talk ratio: {str(e)}") # Prints an error message if talk ratio calculation fails
            return {'speaker_1': 0, 'speaker_2': 0} # Returns a dictionary with zero ratios if an error occurs

    # Method to find the longest continuous speech segment (monologue)
    def find_longest_monologue(self, transcript):
        """Find the longest continuous speech segment"""
        try:
            segments = transcript['segments'] # Gets the list of speech segments from the transcript
            max_duration = 0 # Initializes the maximum duration to 0

            # Iterate through each segment to find the longest one
            for segment in segments:
                duration = segment['end'] - segment['start'] # Calculates the duration of the current segment
                if duration > max_duration: # Checks if the current segment's duration is greater than the maximum duration
                    max_duration = duration # Updates the maximum duration if the current segment is longer

            return max_duration # Returns the duration of the longest monologue
        except Exception as e:
            print(f"Error finding longest monologue: {str(e)}") # Prints an error message if finding the longest monologue fails
            return 0 # Returns 0 if an error occurs

    # Method to count the number of questions in the transcript
    def count_questions(self, transcript):
        """Count the number of questions in the transcript using regex patterns"""
        try:
            text = ' '.join(seg['text'] for seg in transcript['segments']) # Joins all the transcribed text segments into a single string

            # Define question patterns using regular expressions
            question_patterns = [
                r'\?',  # Matches a literal question mark
                r'^(what|who|where|when|why|how|can|could|would|will|do|does|did|is|are|was|were)\s',  # Matches sentences starting with common question words
                r'\s(what|who|where|when|why|how|can|could|would|will|do|does|did|is|are|was|were)\s'  # Matches question words in the middle of a sentence
            ]

            # Split text into sentences using punctuation
            sentences = [s.strip() for s in re.split('[.!?]+', text) if s.strip()] # Splits the text into sentences based on periods, exclamation marks, or question marks

            # Count questions using patterns
            question_count = 0 # Initializes the question count to 0
            for sentence in sentences: # Iterates through each sentence
                for pattern in question_patterns: # Iterates through each question pattern
                    if re.search(pattern, sentence, re.IGNORECASE): # Checks if the sentence matches any of the question patterns (case-insensitive)
                        question_count += 1 # Increments the question count if a pattern is matched
                        break # Breaks the inner loop once a question pattern is found for the sentence

            return question_count # Returns the total number of questions found
        except Exception as e:
            print(f"Error counting questions: {str(e)}") # Prints an error message if counting questions fails
            return 0 # Returns 0 if an error occurs

    # Method to analyze the overall sentiment of the call
    def analyze_sentiment(self, text):
        """Analyze overall call sentiment"""
        try:
            # Split text into smaller chunks to avoid token limit issues with the sentiment analyzer
            max_length = 512 # Defines the maximum length for each text chunk
            chunks = [text[i:i+max_length] for i in range(0, len(text), max_length)] # Creates a list of text chunks

            # Analyze sentiment for each chunk using the sentiment analysis pipeline
            sentiments = [self.sentiment_analyzer(chunk)[0] for chunk in chunks] # Gets the sentiment analysis result for each chunk

            # Calculate overall sentiment based on chunk sentiments
            positive_count = sum(1 for s in sentiments if s['label'] == 'POSITIVE') # Counts the number of chunks classified as POSITIVE
            negative_count = len(sentiments) - positive_count # Counts the number of chunks not classified as POSITIVE (assumed NEGATIVE)

            return 'POSITIVE' if positive_count >= negative_count else 'NEGATIVE' # Returns 'POSITIVE' if there are more positive chunks, otherwise 'NEGATIVE'
        except Exception as e:
            print(f"Error analyzing sentiment: {str(e)}") # Prints an error message if sentiment analysis fails
            return 'NEUTRAL' # Returns 'NEUTRAL' if an error occurs

    # Main method to analyze the call
    def analyze_call(self):
        """Main analysis pipeline"""
        try:
            # Download and process audio
            if not self.download_audio(): # Attempts to download the audio
                raise Exception("Failed to download audio") # Raises an exception if audio download fails

            transcript, audio, sr = self.process_audio() # Processes the audio and gets the transcript, audio data, and sample rate
            if transcript is None: # Checks if audio processing failed
                raise Exception("Failed to process audio") # Raises an exception if audio processing fails

            # Calculate metrics using the processed data
            talk_ratios = self.calculate_talk_ratio(audio, sr) # Calculates the talk time ratios
            longest_monologue = self.find_longest_monologue(transcript) # Finds the duration of the longest monologue
            question_count = self.count_questions(transcript) # Counts the number of questions
            sentiment = self.analyze_sentiment(transcript['text']) # Analyzes the overall sentiment

            return {
                'talk_ratios': talk_ratios, # Returns the calculated talk ratios
                'question_count': question_count, # Returns the counted questions
                'longest_monologue': longest_monologue, # Returns the longest monologue duration
                'sentiment': sentiment, # Returns the overall sentiment
                'transcript': transcript['text'] # Returns the full transcript text
            } # Returns a dictionary containing all the analysis results
        except Exception as e:
            print(f"Error in analysis pipeline: {str(e)}") # Prints an error message if any step in the analysis pipeline fails
            return None # Returns None if an error occurs in the analysis pipeline

# Usage example
youtube_url = 'https://youtube.com/shorts/wuC76EEER7Y?si=OQYGKUlBi8hnN8Oa' # Defines the YouTube URL for analysis
analyzer = CallAnalyzer(youtube_url) # Creates an instance of the CallAnalyzer class
results = analyzer.analyze_call() # Calls the analyze_call method to perform the analysis

# Display results
if results: # Checks if the analysis was successful (results is not None)
    print("=== Call Analysis Results ===") # Prints a header for the results
    print(f"Talk Time Ratios:") # Prints a label for talk time ratios
    for speaker, ratio in results['talk_ratios'].items(): # Iterates through the talk time ratios for each speaker
        print(f"  {speaker}: {ratio:.1f}%") # Prints the talk time ratio for each speaker
    print(f"Number of Questions: {results['question_count']}") # Prints the total number of questions
    print(f"Longest Monologue Duration: {results['longest_monologue']:.2f} seconds") # Prints the duration of the longest monologue
    print(f"Overall Call Sentiment: {results['sentiment']}") # Prints the overall sentiment of the call
    print("\nTranscript:") # Prints a label for the transcript
    print(results['transcript']) # Prints the full transcript
else:
    print("Analysis failed. Please check the error messages above.") # Prints a message if the analysis failed