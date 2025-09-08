import asyncio
import torch
from transformers import VisionEncoderDecoderModel, TrOCRProcessor
import pytesseract
from PIL import Image
import cv2
from playwright.async_api import async_playwright
import speech_recognition as sr
import pyttsx3
import re
import json

# ============ Voice Module ============ #
class VoiceModule:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.tts_engine = pyttsx3.init()
        
        # Configure TTS
        self.tts_engine.setProperty('rate', 150)
        self.tts_engine.setProperty('volume', 0.9)
        
        # Calibrate microphone
        print("🎤 Calibrating microphone for ambient noise...")
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source)
    
    def speak(self, text: str):
        """Convert text to speech"""
        print(f"🤖 Assistant: {text}")
        self.tts_engine.say(text)
        self.tts_engine.runAndWait()
    
    def listen(self, timeout=5, phrase_time_limit=10) -> str:
        """Listen for voice input and convert to text"""
        try:
            print("🎤 Listening for your command...")
            with self.microphone as source:
                # Listen for audio
                audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
            
            print("🔄 Processing speech...")
            # Convert speech to text using Google's speech recognition
            text = self.recognizer.recognize_google(audio)
            print(f"👤 You said: '{text}'")
            return text.lower()
            
        except sr.WaitTimeoutError:
            print("⏰ No speech detected within timeout")
            return ""
        except sr.UnknownValueError:
            print("❌ Could not understand the audio")
            return ""
        except sr.RequestError as e:
            print(f"❌ Speech recognition error: {e}")
            return ""

# ============ Task Parser ============ #
class TaskParser:
    def __init__(self):
        self.task_patterns = {
            'youtube_search': [
                r'search (?:for )?(.+?) on youtube',
                r'play (.+?) on youtube',
                r'find (.+?) (?:video|song|music) on youtube',
                r'youtube (.+)',
                r'open youtube and search (?:for )?(.+)',
                r'go to youtube and play (.+)'
            ],
            'google_search': [
                r'search (?:for )?(.+?) on google',
                r'google (.+)',
                r'find information about (.+)',
                r'look up (.+)'
            ],
            'navigate': [
                r'go to (.+)',
                r'open (.+)',
                r'visit (.+)'
            ],
            'click': [
                r'click (?:on )?(.+)',
                r'press (?:the )?(.+) button',
                r'tap (?:on )?(.+)'
            ],
            'type': [
                r'type (.+)',
                r'enter (.+)',
                r'write (.+)'
            ]
        }
    
    def parse_command(self, voice_text: str) -> dict:
        """Parse voice command and extract task and parameters"""
        voice_text = voice_text.lower().strip()
        
        for task_type, patterns in self.task_patterns.items():
            for pattern in patterns:
                match = re.search(pattern, voice_text)
                if match:
                    return {
                        'task': task_type,
                        'parameter': match.group(1).strip(),
                        'original_text': voice_text
                    }
        
        return {
            'task': 'unknown',
            'parameter': voice_text,
            'original_text': voice_text
        }

# ============ Perception Module ============ #
class PerceptionModule:
    def __init__(self):
        self.processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-stage1")
        self.model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-stage1")
    
    def extract_text(self, image_path: str) -> str:
        """Use TrOCR for OCR on UI screenshots"""
        image = Image.open(image_path).convert("RGB")
        pixel_values = self.processor(image, return_tensors="pt").pixel_values
        generated_ids = self.model.generate(pixel_values)
        generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return generated_text

# ============ Enhanced Automation Module ============ #
class VoiceControlledAgent:
    def __init__(self, page, voice_module):
        self.page = page
        self.voice = voice_module
    
    async def click_element(self, selector: str):
        """Click element by CSS selector"""
        try:
            await self.page.wait_for_selector(selector, timeout=10000)
            await self.page.click(selector)
            print(f"✅ Clicked: {selector}")
            return True
        except Exception as e:
            print(f"❌ Failed to click {selector}: {e}")
            return False
    
    async def type_into(self, selector: str, text: str):
        """Type text into input field"""
        try:
            await self.page.wait_for_selector(selector, timeout=10000)
            await self.page.fill(selector, text)
            print(f"✅ Typed '{text}' into: {selector}")
            return True
        except Exception as e:
            print(f"❌ Failed to type into {selector}: {e}")
            return False
    
    async def press_key(self, key: str):
        """Press a keyboard key"""
        try:
            await self.page.keyboard.press(key)
            print(f"✅ Pressed key: {key}")
            return True
        except Exception as e:
            print(f"❌ Failed to press key {key}: {e}")
            return False
    
    async def execute_youtube_search(self, search_query: str):
        """Execute YouTube search based on voice command"""
        self.voice.speak(f"Searching for {search_query} on YouTube")
        
        # Navigate to YouTube
        print("🌐 Navigating to YouTube...")
        await self.page.goto("https://www.youtube.com", timeout=30000)
        await self.page.wait_for_load_state('networkidle', timeout=30000)
        
        # Find and use search box
        search_selectors = [
            "input#search",
            "input[name='search_query']",
            "#search-input input",
            "input[placeholder*='Search']",
            "ytd-searchbox input"
        ]
        
        search_success = False
        for selector in search_selectors:
            try:
                print(f"🔍 Trying selector: {selector}")
                await self.page.wait_for_selector(selector, timeout=5000)
                await self.type_into(selector, search_query)
                await self.press_key("Enter")
                search_success = True
                break
            except:
                continue
        
        if not search_success:
            self.voice.speak("Sorry, I couldn't find the search box on YouTube")
            return False
        
        # Wait for results and click first video
        await self.page.wait_for_load_state('networkidle', timeout=20000)
        
        video_selectors = [
            "ytd-video-renderer #video-title",
            "ytd-video-renderer a#video-title",
            ".ytd-video-renderer #video-title",
            "a#video-title"
        ]
        
        for selector in video_selectors:
            try:
                await self.page.wait_for_selector(selector, timeout=10000)
                video_elements = await self.page.query_selector_all(selector)
                if video_elements:
                    await video_elements[0].click()
                    self.voice.speak("Playing the video now")
                    return True
            except:
                continue
        
        self.voice.speak("Found search results but couldn't play the video")
        return False
    
    async def execute_google_search(self, search_query: str):
        """Execute Google search"""
        self.voice.speak(f"Searching for {search_query} on Google")
        
        await self.page.goto(f"https://www.google.com/search?q={search_query.replace(' ', '+')}")
        await self.page.wait_for_load_state('networkidle')
        self.voice.speak("Here are the search results")
        return True
    
    async def execute_navigation(self, url: str):
        """Navigate to a website"""
        # Add protocol if missing
        if not url.startswith(('http://', 'https://')):
            if '.' in url:
                url = f"https://{url}"
            else:
                url = f"https://www.{url}.com"
        
        self.voice.speak(f"Navigating to {url}")
        try:
            await self.page.goto(url, timeout=30000)
            await self.page.wait_for_load_state('networkidle')
            self.voice.speak("Page loaded successfully")
            return True
        except Exception as e:
            self.voice.speak("Sorry, I couldn't load that website")
            return False

# ============ Main Voice-Controlled Demo ============ #
async def voice_controlled_demo():
    voice = VoiceModule()
    parser = TaskParser()
    
    voice.speak("Hello! I'm your voice-controlled web automation assistant. I'm ready to help you browse the web.")
    
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(
                headless=False,
                args=[
                    '--no-sandbox',
                    '--disable-blink-features=AutomationControlled',
                    '--disable-web-security'
                ]
            )
            
            context = await browser.new_context(
                user_agent='Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
            )
            page = await context.new_page()
            agent = VoiceControlledAgent(page, voice)
            
            voice.speak("Browser is ready. What would you like me to do? You can say things like:")
            voice.speak("Search for Alan Walker Faded on YouTube")
            voice.speak("Or, Go to Google and search for Python tutorials")
            voice.speak("Say 'quit' or 'exit' to stop")
            
            while True:
                try:
                    # Listen for voice command
                    voice_input = voice.listen(timeout=10, phrase_time_limit=15)
                    
                    if not voice_input:
                        voice.speak("I didn't hear anything. Please try again or say 'quit' to exit.")
                        continue
                    
                    # Check for exit commands
                    if any(word in voice_input for word in ['quit', 'exit', 'stop', 'bye', 'goodbye']):
                        voice.speak("Goodbye! Thanks for using the voice-controlled web agent.")
                        break
                    
                    # Parse the command
                    parsed_command = parser.parse_command(voice_input)
                    print(f"🧠 Parsed command: {parsed_command}")
                    
                    # Execute the appropriate task
                    if parsed_command['task'] == 'youtube_search':
                        await agent.execute_youtube_search(parsed_command['parameter'])
                    
                    elif parsed_command['task'] == 'google_search':
                        await agent.execute_google_search(parsed_command['parameter'])
                    
                    elif parsed_command['task'] == 'navigate':
                        await agent.execute_navigation(parsed_command['parameter'])
                    
                    elif parsed_command['task'] == 'unknown':
                        voice.speak("I'm not sure what you want me to do. Please try saying something like 'search for music on YouTube' or 'go to Google'")
                    
                    # Ask for next command
                    await asyncio.sleep(2)
                    voice.speak("What would you like me to do next?")
                    
                except KeyboardInterrupt:
                    voice.speak("Stopping the assistant. Goodbye!")
                    break
                except Exception as e:
                    print(f"❌ Error: {e}")
                    voice.speak("Sorry, something went wrong. Please try again.")
            
            await browser.close()
            
    except Exception as e:
        print(f"💥 An error occurred: {e}")
        voice.speak("Sorry, there was a technical problem. Please restart the application.")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("🚀 Starting Voice-Controlled Web Automation Agent...")
    print("📋 Requirements: Make sure you have a working microphone and internet connection")
    asyncio.run(voice_controlled_demo())






#AI & ML Frameworks → PyTorch, HuggingFace Transformers (TrOCR).

#OCR → TrOCR, PyTesseract, Pillow, OpenCV.

#Web Automation → Playwright + Asyncio.

#Speech Processing → SpeechRecognition, Pyttsx3, PyAudio.

#Natural Language Processing → Regex-based command parsing.

#Utilities → JSON, regex, traceback, logging.