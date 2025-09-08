import re
import asyncio
import torch
import io
import base64
from playwright.async_api import async_playwright
from sentence_transformers import SentenceTransformer, util
import easyocr
import speech_recognition as sr
import pyttsx3
from transformers import CLIPProcessor, CLIPModel, BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import numpy as np

# -------------------------------
# Voice Interface
# -------------------------------
class VoiceInterface:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.tts_engine = pyttsx3.init()
        self.wake_word = "agent"

    def listen(self):
        """Listen for user speech and return transcribed text"""
        with sr.Microphone() as source:
            print("🎙 Listening...")
            audio = self.recognizer.listen(source)
        try:
            command = self.recognizer.recognize_google(audio)
            print(f"🗣 Heard: {command}")
            return command.lower()
        except sr.UnknownValueError:
            return ""
        except sr.RequestError:
            return ""

    def speak(self, text):
        """Convert text to speech"""
        print(f"🤖 Agent: {text}")
        self.tts_engine.say(text)
        self.tts_engine.runAndWait()

    def detect_wake_word(self, text):
        return self.wake_word in text

# -------------------------------
# Vision + Language Perception
# -------------------------------
class VisionLanguagePerceptionModule:
    def __init__(self):
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

    def analyze_ui(self, screenshot_path):
        image = Image.open(screenshot_path)
        clip_inputs = self.clip_processor(images=image, return_tensors="pt")
        clip_features = self.clip_model.get_image_features(**clip_inputs)

        blip_inputs = self.blip_processor(image, return_tensors="pt")
        caption_ids = self.blip_model.generate(**blip_inputs)
        caption = self.blip_processor.decode(caption_ids[0], skip_special_tokens=True)

        return clip_features, caption

# -------------------------------
# OCR for text on UI
# -------------------------------
class AdvancedOCRModule:
    def __init__(self):
        self.reader = easyocr.Reader(["en"])

    def extract_text_with_coordinates(self, screenshot_path):
        """Extract text with bounding box coordinates"""
        result = self.reader.readtext(screenshot_path)
        text_elements = []
        for (bbox, text, confidence) in result:
            if confidence > 0.5:  # Only high-confidence text
                # Calculate center point of bounding box
                x_coords = [point[0] for point in bbox]
                y_coords = [point[1] for point in bbox]
                center_x = sum(x_coords) / len(x_coords)
                center_y = sum(y_coords) / len(y_coords)
                
                text_elements.append({
                    'text': text,
                    'center_x': center_x,
                    'center_y': center_y,
                    'confidence': confidence,
                    'bbox': bbox
                })
        return text_elements

# -------------------------------
# Embedding Module
# -------------------------------
class ElementEmbeddingModule:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def encode_element(self, element_text, visual_features=None):
        text_embedding = self.model.encode(element_text, convert_to_tensor=True)
        if visual_features is not None:
            return torch.cat((text_embedding, visual_features), dim=-1)
        return text_embedding

    def encode_elements_batch(self, element_texts):
        """Encode multiple elements at once for efficiency"""
        return self.model.encode(element_texts, convert_to_tensor=True)

# -------------------------------
# Instruction Encoder
# -------------------------------
class InstructionEncoder:
    def __init__(self):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def encode(self, instruction):
        return self.model.encode(instruction, convert_to_tensor=True)

# -------------------------------
# Matcher
# -------------------------------
class SemanticMatcher:
    def match(self, instruction_embedding, element_embeddings, threshold=0.4):
        """Find the best matching element with lower threshold for better matching"""
        cos_scores = util.pytorch_cos_sim(instruction_embedding, element_embeddings)[0]
        best_score, best_idx = torch.max(cos_scores, dim=0)
        if best_score > threshold:
            return best_idx.item(), best_score.item()
        return None, None

    def match_with_scores(self, instruction_embedding, element_embeddings):
        """Return all matches with their scores for debugging"""
        cos_scores = util.pytorch_cos_sim(instruction_embedding, element_embeddings)[0]
        return [(i, score.item()) for i, score in enumerate(cos_scores)]

# -------------------------------
# Element Finder
# -------------------------------
class ElementFinder:
    def __init__(self, page):
        self.page = page

    async def find_clickable_elements(self):
        """Find all clickable elements on the page"""
        clickable_elements = []
        
        # Common clickable selectors
        selectors = [
            'button',
            'a[href]',
            'input[type="submit"]',
            'input[type="button"]',
            '[role="button"]',
            '[onclick]',
            'div[data-testid]',
            'span[data-testid]',
            '.btn',
            '.button',
            '[tabindex="0"]'
        ]
        
        for selector in selectors:
            try:
                elements = await self.page.query_selector_all(selector)
                for element in elements:
                    # Check if element is visible
                    is_visible = await element.is_visible()
                    if is_visible:
                        # Get element text
                        text_content = await element.text_content()
                        inner_text = await element.inner_text() if not text_content else text_content
                        
                        # Get element attributes that might contain useful info
                        aria_label = await element.get_attribute('aria-label')
                        title = await element.get_attribute('title')
                        data_testid = await element.get_attribute('data-testid')
                        class_name = await element.get_attribute('class')
                        
                        # Combine all text sources
                        combined_text = ' '.join(filter(None, [
                            inner_text, 
                            aria_label, 
                            title, 
                            data_testid,
                            class_name
                        ]))
                        
                        if combined_text and len(combined_text.strip()) > 0:
                            # Get bounding box
                            bbox = await element.bounding_box()
                            if bbox:
                                clickable_elements.append({
                                    'element': element,
                                    'text': combined_text.strip()[:100],  # Limit text length
                                    'bbox': bbox,
                                    'center_x': bbox['x'] + bbox['width'] / 2,
                                    'center_y': bbox['y'] + bbox['height'] / 2
                                })
            except Exception as e:
                continue
        
        return clickable_elements

# -------------------------------
# Executor
# -------------------------------
class ActionExecutor:
    def __init__(self, page):
        self.page = page

    async def execute(self, action, target=None, value=None):
        if action == "click" and target:
            await target.click()
        elif action == "type" and target and value:
            await target.type(value)
        elif action == "scroll_down":
            await self.page.mouse.wheel(0, 500)
        elif action == "scroll_up":
            await self.page.mouse.wheel(0, -500)
        elif action == "navigate" and value:
            await self.page.goto(value)

# -------------------------------
# Agent Orchestrator
# -------------------------------
class VoiceControlledWebAgent:
    def __init__(self):
        self.voice = VoiceInterface()
        self.vision = VisionLanguagePerceptionModule()
        self.ocr = AdvancedOCRModule()
        self.embedding = ElementEmbeddingModule()
        self.encoder = InstructionEncoder()
        self.matcher = SemanticMatcher()
        self.browser = None
        self.page = None
        self.element_finder = None
        self.executor = None

    async def setup_browser(self):
        playwright = await async_playwright().start()
        self.browser = await playwright.chromium.launch(headless=False)
        self.page = await self.browser.new_page()
        self.element_finder = ElementFinder(self.page)
        self.executor = ActionExecutor(self.page)

    async def take_screenshot(self):
        """Take a screenshot for analysis"""
        screenshot_bytes = await self.page.screenshot()
        return io.BytesIO(screenshot_bytes)

    async def find_and_click_element(self, instruction):
        """Find and click element based on voice instruction"""
        try:
            # First, try to find clickable elements using DOM
            clickable_elements = await self.element_finder.find_clickable_elements()
            
            if not clickable_elements:
                self.voice.speak("No clickable elements found on this page.")
                return False

            print(f"Found {len(clickable_elements)} clickable elements")
            
            # Extract text from elements for semantic matching
            element_texts = [elem['text'] for elem in clickable_elements]
            
            # Encode instruction and elements
            instruction_embedding = self.encoder.encode(instruction)
            element_embeddings = self.embedding.encode_elements_batch(element_texts)
            
            # Find best match
            best_idx, score = self.matcher.match(instruction_embedding, element_embeddings)
            
            if best_idx is not None:
                target_element = clickable_elements[best_idx]
                element_text = target_element['text']
                
                print(f"Best match: '{element_text}' (score: {score:.3f})")
                self.voice.speak(f"Clicking on {element_text}")
                
                # Click the element
                await target_element['element'].click()
                await asyncio.sleep(1)  # Wait for potential page changes
                return True
            else:
                # If no good DOM match, try OCR as fallback
                return await self.find_and_click_with_ocr(instruction)
                
        except Exception as e:
            print(f"Error in find_and_click_element: {e}")
            return False

    async def find_and_click_with_ocr(self, instruction):
        """Fallback method using OCR to find elements"""
        try:
            # Take screenshot
            screenshot_buffer = await self.take_screenshot()
            
            # Save temporarily for OCR
            temp_path = "temp_screenshot.png"
            with open(temp_path, "wb") as f:
                f.write(screenshot_buffer.getvalue())
            
            # Extract text with coordinates using OCR
            text_elements = self.ocr.extract_text_with_coordinates(temp_path)
            
            if not text_elements:
                self.voice.speak("No text elements found on the page.")
                return False
            
            # Encode instruction and text elements
            instruction_embedding = self.encoder.encode(instruction)
            element_texts = [elem['text'] for elem in text_elements]
            element_embeddings = self.embedding.encode_elements_batch(element_texts)
            
            # Find best match
            best_idx, score = self.matcher.match(instruction_embedding, element_embeddings)
            
            if best_idx is not None:
                target_element = text_elements[best_idx]
                element_text = target_element['text']
                
                print(f"OCR match: '{element_text}' (score: {score:.3f})")
                self.voice.speak(f"Clicking on {element_text}")
                
                # Click at the text location
                await self.page.mouse.click(target_element['center_x'], target_element['center_y'])
                await asyncio.sleep(1)
                return True
            else:
                self.voice.speak("Could not find a matching element to click.")
                return False
                
        except Exception as e:
            print(f"Error in OCR fallback: {e}")
            self.voice.speak("Sorry, I couldn't find that element.")
            return False

    async def handle_search(self, instruction):
        """Handle search commands for multiple platforms"""
        query_match = re.search(
            r"search (.+?)( on (youtube|google|github|twitter|reddit|facebook|linkedin|instagram)|$)",
            instruction,
            re.IGNORECASE,
        )
        if query_match:
            query = query_match.group(1).strip()
            platform = (query_match.group(3) or "google").lower()

            self.voice.speak(f"Searching {platform.capitalize()} for {query}")

            search_urls = {
                "google": ("https://www.google.com/search?q={}", "input[name='q']"),
                "youtube": ("https://www.youtube.com/results?search_query={}", "input#search"),
                "github": ("https://github.com/search?q={}", "input[name='q']"),
                "twitter": ("https://twitter.com/search?q={}", "input[data-testid='SearchBox_Search_Input']"),
                "reddit": ("https://www.reddit.com/search/?q={}", "input#header-search-bar"),
                "facebook": ("https://www.facebook.com/search/top?q={}", None),
                "linkedin": ("https://www.linkedin.com/search/results/all/?keywords={}", None),
                "instagram": ("https://www.instagram.com/explore/tags/{}/", None),
            }

            if platform in search_urls:
                url, selector = search_urls[platform]
                await self.page.goto(url.format(query.replace(" ", "+")))
                if selector:
                    try:
                        search_box = await self.page.wait_for_selector(selector, timeout=5000)
                        await search_box.fill(query)
                        await search_box.press("Enter")
                    except:
                        pass
            return True
        return False

    def is_click_command(self, instruction):
        """Check if the instruction is a click command"""
        click_keywords = [
            'click', 'press', 'tap', 'hit', 'select', 'choose',
            'open', 'go to', 'navigate to', 'access'
        ]
        return any(keyword in instruction.lower() for keyword in click_keywords)

    async def run(self):
        await self.setup_browser()
        self.voice.speak("Agent online. Say commands like 'open YouTube', 'search cats on Google', or 'click on sign in button'.")

        while True:
            command = self.voice.listen()
            if not command:
                continue

            # Case 1: Wake word + instruction
            if self.voice.detect_wake_word(command):
                instruction = command.replace(self.voice.wake_word, "").strip()
                if not instruction:
                    self.voice.speak("Yes, I'm listening.")
                    instruction = self.voice.listen()
                if not instruction:
                    continue
            else:
                # Case 2: No wake word, process directly
                instruction = command.strip()

            if "exit" in instruction:
                self.voice.speak("Shutting down. Goodbye.")
                await self.browser.close()
                break

            # Handle searches
            if await self.handle_search(instruction):
                continue

            # Handle open site
            url = self.extract_url_from_instruction(instruction)
            if url:
                self.voice.speak(f"Opening {url}")
                await self.page.goto(url)
                continue

            # Handle scroll
            if "scroll down" in instruction:
                await self.page.mouse.wheel(0, 500)
                self.voice.speak("Scrolled down.")
                continue
            if "scroll up" in instruction:
                await self.page.mouse.wheel(0, -500)
                self.voice.speak("Scrolled up.")
                continue

            # Handle reload
            if "reload" in instruction or "refresh" in instruction:
                await self.page.reload()
                self.voice.speak("Page reloaded.")
                continue

            # Handle click commands - NEW FUNCTIONALITY
            if self.is_click_command(instruction):
                success = await self.find_and_click_element(instruction)
                if not success:
                    self.voice.speak("I couldn't find that element. Try being more specific.")
                continue

            # Handle typing into input fields
            if "type" in instruction and " in " in instruction:
                # Extract what to type and where
                parts = instruction.split(" in ")
                if len(parts) == 2:
                    text_to_type = parts[0].replace("type", "").strip()
                    target_field = parts[1].strip()
                    
                    # First find the input field
                    if await self.find_and_click_element(f"click on {target_field}"):
                        await asyncio.sleep(0.5)
                        await self.page.keyboard.type(text_to_type)
                        self.voice.speak(f"Typed {text_to_type}")
                continue

            # Fallback
            self.voice.speak(f"I heard: {instruction}. Try commands like 'click on button name', 'open website', or 'search something'.")

    def extract_url_from_instruction(self, instruction):
        """Detects which site to open"""
        site_keywords = {
            "youtube": "https://www.youtube.com",
            "google": "https://www.google.com",
            "twitter": "https://twitter.com",
            "github": "https://github.com",
            "reddit": "https://www.reddit.com",
            "facebook": "https://www.facebook.com",
            "instagram": "https://www.instagram.com",
            "linkedin": "https://www.linkedin.com",
        }
        for site, url in site_keywords.items():
            if site in instruction.lower():
                return url
        return None

# -------------------------------
# Entry Point
# -------------------------------
if __name__ == "__main__":
    agent = VoiceControlledWebAgent()
    asyncio.run(agent.run())