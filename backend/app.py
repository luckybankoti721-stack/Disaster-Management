import os
import json
import cv2
import numpy as np
import requests
import re
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename
from datetime import datetime

app = Flask(__name__)
CORS(app)

# 🔹 In-memory storage (instead of MySQL)
incidents_db = []
incident_counter = 1

# 🔹 File upload config
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# 🔹 AI Validation Functions
def validate_image_authenticity(image_path):
    """
    Advanced AI-powered image validation to detect fake/synthetic images
    """
    try:
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            return False, "Invalid image file"
        
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        
        # 1. Enhanced AI-generated artifact detection
        # Check for frequency domain anomalies
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.log(np.abs(f_shift) + 1)
        
        # Look for grid-like patterns (common in AI-generated images)
        center_y, center_x = height // 2, width // 2
        grid_score = 0
        
        # Check for regular grid patterns with bounds checking
        max_grid_size = min(height, width)
        for i in range(0, max_grid_size, 50):
            if i < max_grid_size:
                try:
                    # Check positive offsets
                    if center_y + i < height and center_x + i < width:
                        grid_score += magnitude_spectrum[center_y + i, center_x + i]
                    # Check negative offsets
                    if center_y - i >= 0 and center_x - i >= 0:
                        grid_score += magnitude_spectrum[center_y - i, center_x - i]
                except IndexError:
                    continue  # Skip if index is out of bounds
        
        if grid_score > 100000:  # Very high threshold - only flag extremely obvious grid patterns
            print(f"⚠️ High grid score detected: {grid_score}, but accepting image anyway")
            # Don't reject based on grid patterns alone - too many false positives
        
        # 2. Check for unrealistic noise patterns (more lenient)
        # AI-generated images often have uniform noise
        noise_variance = np.var(gray)
        if noise_variance < 10:  # Much more lenient threshold
            return False, "Unrealistic noise patterns (too uniform)"
        
        # 3. Enhanced metadata analysis (optional - many legitimate images lack EXIF)
        try:
            pil_image = Image.open(image_path)
            exif = pil_image._getexif()
            
            # Check for suspicious software tags only if metadata exists
            if exif and 305 in exif:  # Software tag
                software = exif[305].lower()
                ai_indicators = ['dall-e', 'midjourney', 'stable diffusion', 'ai', 'generated']
                if any(indicator in software for indicator in ai_indicators):
                    return False, f"AI generation software detected: {software}"
            
            # Note: Missing EXIF data is common and not suspicious
            # Many legitimate images from social media, screenshots, or edited photos lack EXIF
            if exif is None:
                print(f"⚠️ No EXIF metadata found for {image_path}, but this is common for legitimate images")
                    
        except Exception as e:
            print(f"Metadata analysis error: {e}")
            # Don't fail validation due to metadata errors
        
        # 4. Color distribution analysis
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        value = hsv[:, :, 2]
        
        # Check for unrealistic color distributions (more lenient)
        if np.std(saturation) < 5:  # Much more lenient
            return False, "Unrealistic color saturation (too uniform)"
        
        if np.std(value) < 10:  # Much more lenient
            return False, "Unrealistic brightness distribution"
        
        # 5. Edge analysis for AI artifacts
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (height * width)
        
        # AI-generated images often have either too many or too few edges (more lenient)
        if edge_density < 0.001:  # Much more lenient
            return False, "Too few edges detected (suspicious)"
        elif edge_density > 0.5:  # More lenient upper bound
            return False, "Excessive edge density (AI artifact)"
        
        # 6. Texture analysis
        # Calculate local binary pattern variance
        lbp = calculate_lbp(gray)
        lbp_variance = np.var(lbp)
        
        if lbp_variance < 5:  # More lenient threshold
            return False, "Unrealistic texture patterns detected"
        
        # 7. Compression artifact analysis (more lenient)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var < 20:  # Much more lenient threshold
            return False, "Image appears artificially smoothed or compressed"
        
        # 8. Check for repeated patterns (common in AI generation) - optional warning only
        pattern_score = detect_repeated_patterns(gray)
        if pattern_score > 10.0:  # Very high threshold - only flag extremely obvious patterns
            print(f"⚠️ High pattern score detected: {pattern_score}, but accepting image anyway")
            # Don't reject based on patterns alone - too many false positives
        
        return True, "Image appears authentic and legitimate"
        
    except Exception as e:
        return False, f"Image validation error: {str(e)}"

def calculate_lbp(image):
    """
    Calculate Local Binary Pattern for texture analysis
    """
    try:
        # Simple LBP implementation
        height, width = image.shape
        
        # Check if image is too small for LBP analysis
        if height < 3 or width < 3:
            return np.zeros((10, 10))
        
        lbp = np.zeros((height-2, width-2), dtype=np.uint8)
        
        for i in range(1, height-1):
            for j in range(1, width-1):
                try:
                    center = image[i, j]
                    code = 0
                    code |= (image[i-1, j-1] > center) << 7
                    code |= (image[i-1, j] > center) << 6
                    code |= (image[i-1, j+1] > center) << 5
                    code |= (image[i, j+1] > center) << 4
                    code |= (image[i+1, j+1] > center) << 3
                    code |= (image[i+1, j] > center) << 2
                    code |= (image[i+1, j-1] > center) << 1
                    code |= (image[i, j-1] > center) << 0
                    lbp[i-1, j-1] = code
                except IndexError:
                    continue  # Skip if any index is out of bounds
        
        return lbp
    except Exception as e:
        print(f"LBP calculation error: {e}")
        return np.zeros((10, 10))

def detect_repeated_patterns(image):
    """
    Detect repeated patterns that are common in AI-generated images
    """
    try:
        # Convert to frequency domain
        f_transform = np.fft.fft2(image)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)
        
        # Look for regular patterns in frequency domain
        height, width = magnitude.shape
        center_y, center_x = height // 2, width // 2
        
        # Check for regular spacing in frequency components
        pattern_score = 0
        max_radius = min(height, width) // 4
        
        # Ensure we have a reasonable range to work with
        if max_radius < 10:
            return 0  # Image too small for pattern analysis
        
        for radius in range(10, max_radius, 20):
            for angle in range(0, 360, 45):
                y = int(center_y + radius * np.cos(np.radians(angle)))
                x = int(center_x + radius * np.sin(np.radians(angle)))
                
                # Strict bounds checking
                if 0 <= y < height and 0 <= x < width:
                    try:
                        pattern_score += magnitude[y, x]
                    except IndexError:
                        continue  # Skip if index is out of bounds
        
        return pattern_score / 10000  # Much more lenient normalization
    except Exception as e:
        print(f"Pattern detection error: {e}")
        return 0

def analyze_image_content(image_path):
    """
    Advanced content analysis to detect inappropriate or fake content
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            return False, "Cannot read image"
        
        # Check image dimensions (too small might be fake)
        height, width = image.shape[:2]
        if width < 200 or height < 200:
            return False, "Image resolution too low (suspicious)"
        
        # Check for black/white images (might be fake)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if np.std(gray) < 10:
            return False, "Image lacks detail (suspicious)"
        
        # Check for uniform backgrounds (common in fake images)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (height * width)
        if edge_density < 0.01:
            return False, "Image lacks edge detail (suspicious)"
        
        # Check for realistic lighting
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        value_channel = hsv[:, :, 2]
        lighting_variance = np.var(value_channel)
        
        if lighting_variance < 100:
            return False, "Unrealistic lighting patterns detected"
        
        return True, "Image content appears legitimate"
        
    except Exception as e:
        return False, f"Content analysis error: {str(e)}"

def validate_location_authenticity(location_text):
    """
    Advanced AI-powered location validation to detect fake locations
    """
    try:
        if not location_text or len(location_text.strip()) < 2:
            return False, "Location text too short or empty"
        
        location_text = location_text.strip()
        
        # 1. Check for suspicious patterns
        suspicious_patterns = [
            'test', 'fake', 'dummy', 'example', 'sample', 'placeholder',
            '123', 'abc', 'xyz', 'qwerty', 'asdf', 'random', 'unknown',
            'middle of nowhere', 'nowhere', 'fake location', 'test location'
        ]
        
        location_lower = location_text.lower()
        for pattern in suspicious_patterns:
            if pattern in location_lower:
                return False, f"Suspicious location pattern detected: '{pattern}'"
        
        # 2. Check for coordinate-like patterns (allow coordinates but validate them)
        import re
        coord_patterns = [
            r'\d+\.\d+,\s*\d+\.\d+',  # lat,lon format
            r'\(\d+\.\d+,\s*\d+\.\d+\)',  # (lat,lon) format
            r'\d+°\d+\'\d+"[NS],\s*\d+°\d+\'\d+"[EW]'  # DMS format
        ]
        
        # If coordinates are detected, validate them instead of rejecting
        coordinates_detected = False
        for pattern in coord_patterns:
            if re.search(pattern, location_text):
                coordinates_detected = True
                break
        
        if coordinates_detected:
            # Extract coordinates and validate them
            coord_match = re.search(r'(\d+\.\d+)[,\s]+(\d+\.\d+)', location_text)
            if coord_match:
                try:
                    lat = float(coord_match.group(1))
                    lon = float(coord_match.group(2))
                    
                    # Basic coordinate validation
                    if -90 <= lat <= 90 and -180 <= lon <= 180:
                        return True, f"Valid coordinates: {lat}, {lon}"
                    else:
                        return False, "Invalid coordinate values"
                except ValueError:
                    return False, "Invalid coordinate format"
        
        # 3. Check for unrealistic location names (very lenient)
        unrealistic_patterns = [
            r'^[0-9]+$',  # Only numbers
            r'^[A-Za-z0-9]{1}$',  # Only single character
            r'^[A-Za-z0-9]{100,}$'  # Extremely long without spaces
        ]
        
        for pattern in unrealistic_patterns:
            if re.match(pattern, location_text):
                return False, "Unrealistic location name pattern"
        
        # 4. Use geocoding API to validate location (optional - if service is available)
        try:
            geocoding_url = "https://nominatim.openstreetmap.org/search"
            params = {
                'q': location_text,
                'format': 'json',
                'limit': 1,
                'addressdetails': 1
            }
            
            response = requests.get(geocoding_url, params=params, timeout=5)
            if response.status_code != 200:
                # If geocoding service is unavailable, accept the location based on other checks
                print(f"⚠️ Geocoding service unavailable (status: {response.status_code}), accepting location based on other validations")
                return True, f"Location accepted: {location_text} (geocoding service unavailable)"
            
            data = response.json()
            if not data:
                # If no geocoding results, still accept if it passes other checks
                print(f"⚠️ No geocoding results for '{location_text}', accepting based on other validations")
                return True, f"Location accepted: {location_text} (not found in geocoding database)"
            
            location = data[0]
            lat = float(location['lat'])
            lon = float(location['lon'])
            
            # 5. Geographic sanity checks
            if abs(lat) > 90 or abs(lon) > 180:
                return False, "Invalid coordinates"
            
            # 6. Check if location is on land (basic check)
            if location.get('type') in ['water', 'ocean', 'sea', 'lake', 'river']:
                return False, "Location appears to be in water"
            
            # 7. Check for suspicious coordinate patterns
            if (lat * 1000) % 1 == 0 or (lon * 1000) % 1 == 0:
                return False, "Suspicious coordinate pattern detected"
            
            # 8. Check location confidence score (very lenient)
            if 'importance' in location:
                importance = float(location['importance'])
                if importance < 0.001:  # Extremely low importance only
                    print(f"⚠️ Low importance location: {importance}, but accepting anyway")
            
            # 9. Validate address components (very lenient)
            address = location.get('address', {})
            if not address:
                print(f"⚠️ No address details for '{location_text}', but accepting anyway")
            
            # Check for required address components (very lenient - accept almost anything)
            required_components = ['city', 'town', 'village', 'state', 'country', 'county', 'district', 'suburb', 'neighbourhood']
            found_components = sum(1 for comp in required_components if comp in address)
            
            if found_components < 1:
                print(f"⚠️ Few address components for '{location_text}', but accepting anyway")
            
            # 10. Check for realistic location names (very lenient)
            display_name = location.get('display_name', '')
            if len(display_name) < 3:  # Very short names only
                print(f"⚠️ Short display name: '{display_name}', but accepting anyway")
            
            # 11. Check for location type consistency (very lenient)
            location_type = location.get('type', '')
            if location_type in ['boundary']:  # Only reject boundary types
                print(f"⚠️ Boundary location type: {location_type}, but accepting anyway")
            
            return True, f"Location validated: {display_name}"
            
        except requests.exceptions.Timeout:
            return False, "Location validation timeout"
        except requests.exceptions.RequestException as e:
            return False, f"Location validation error: {str(e)}"
        except Exception as e:
            return False, f"Location validation failed: {str(e)}"
        
    except Exception as e:
        return False, f"Location validation error: {str(e)}"

def detect_fake_location_patterns(location_text):
    """
    Detect common fake location patterns
    """
    try:
        location_lower = location_text.lower()
        
        # Common fake location indicators
        fake_indicators = [
            'test', 'fake', 'dummy', 'example', 'sample', 'placeholder',
            'random', 'unknown', 'nowhere', 'middle of nowhere',
            'fake city', 'test town', 'dummy location', 'example place',
            'asdf', 'qwerty', '123', 'abc', 'xyz', 'aaa', 'bbb',
            'narnia', 'hogwarts', 'middle earth', 'westeros', 'neverland'
        ]
        
        for indicator in fake_indicators:
            if indicator in location_lower:
                return True, f"Fake location indicator detected: '{indicator}'"
        
        # Check for unrealistic patterns
        import re
        
        # Too many repeated characters
        if re.search(r'(.)\1{4,}', location_text):
            return True, "Too many repeated characters"
        
        # Only numbers
        if re.match(r'^[0-9\s]+$', location_text):
            return True, "Location contains only numbers"
        
        # Only single letters
        if re.match(r'^[A-Za-z]\s*$', location_text):
            return True, "Location is only a single letter"
        
        # Too short (very lenient)
        if len(location_text.strip()) < 2:
            return True, "Location name too short"
        
        # Too long without spaces
        if len(location_text) > 50 and ' ' not in location_text:
            return True, "Location name too long without spaces"
        
        return False, "No fake patterns detected"
        
    except Exception as e:
        return False, f"Pattern detection error: {str(e)}"

# ------------------------------------------------------
# 📌 Route: Submit incident (POST)
# ------------------------------------------------------
@app.route("/api/incidents", methods=["POST"])
def create_incident():
    global incident_counter
    
    try:
        print("🔵 Received POST request to /api/incidents")
        print("🔵 Form data:", request.form)
        print("🔵 Files:", request.files)
        
        data = request.form
        files = request.files.getlist("files")
        location = data.get("location", "")

        # 🔹 AI Location Validation
        if location:
            print("🔍 Validating location with AI...")
            
            # First check for fake patterns
            fake_detected, fake_message = detect_fake_location_patterns(location)
            if fake_detected:
                print(f"🔴 Fake location pattern detected: {fake_message}")
                return jsonify({
                    "error": "Fake location detected",
                    "details": fake_message,
                    "type": "fake_location_detection"
                }), 400
            
            # Then validate location authenticity
            location_valid, location_message = validate_location_authenticity(location)
            if not location_valid:
                print(f"🔴 Location validation failed: {location_message}")
                return jsonify({
                    "error": "Location validation failed",
                    "details": location_message,
                    "type": "location_validation"
                }), 400
            print(f"✅ Location validated: {location_message}")

        # Save and validate uploaded files
        saved_files = []
        validation_results = []
        
        for file in files:
            if file.filename:
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
                file.save(filepath)
                
                # 🔹 AI Image Validation
                print(f"🔍 Validating image: {filename}")
                
                # Check if it's an image file
                if file.content_type.startswith('image/'):
                    # Validate image authenticity
                    image_valid, image_message = validate_image_authenticity(filepath)
                    if not image_valid:
                        print(f"🔴 Image validation failed: {image_message}")
                        # Remove the invalid file
                        os.remove(filepath)
                        return jsonify({
                            "error": "Fake image detected",
                            "details": image_message,
                            "type": "fake_image_detection"
                        }), 400
                    
                    # Analyze image content
                    content_valid, content_message = analyze_image_content(filepath)
                    if not content_valid:
                        print(f"🔴 Content analysis failed: {content_message}")
                        os.remove(filepath)
                        return jsonify({
                            "error": "Image content analysis failed",
                            "details": content_message,
                            "type": "content_validation"
                        }), 400
                    
                    validation_results.append({
                        "file": filename,
                        "authenticity": "✅ Validated",
                        "content": "✅ Legitimate"
                    })
                    print(f"✅ Image validated: {filename}")
                
                saved_files.append(filename)
                print(f"🔵 Saved file: {filename}")

        # Create incident record with validation results
        incident = {
            "id": incident_counter,
            "full_name": data.get("fullName"),
            "phone_number": data.get("phoneNumber"),
            "email": data.get("email"),
            "location": data.get("location"),
            "incident_type": data.get("incidentType"),
            "description": data.get("description"),
            "files": saved_files,
            "validation_results": validation_results,
            "created_at": datetime.now().isoformat()
        }
        
        print("🔵 Created incident:", incident)
        
        incidents_db.append(incident)
        report_id = incident_counter
        incident_counter += 1

        print(f"🔵 Incident saved with ID: {report_id}")
        return jsonify({
            "message": "Incident reported successfully", 
            "reportId": report_id,
            "validation": {
                "location": location_message if location else "No location provided",
                "images": validation_results
            }
        }), 201
        
    except Exception as e:
        print(f"🔴 Error in create_incident: {str(e)}")
        return jsonify({"error": str(e)}), 500

# ------------------------------------------------------
# 📌 Route: Get all incidents (GET)
# ------------------------------------------------------
@app.route("/api/incidents", methods=["GET"])
def get_incidents():
    return jsonify(incidents_db)

# ------------------------------------------------------
# 📌 Route: Get single incident by ID (GET)
# ------------------------------------------------------
@app.route("/api/incidents/<int:incident_id>", methods=["GET"])
def get_incident(incident_id):
    incident = next((inc for inc in incidents_db if inc["id"] == incident_id), None)
    
    if incident:
        return jsonify(incident)
    else:
        return jsonify({"error": "Incident not found"}), 404

# ------------------------------------------------------
# 📌 Route: Serve uploaded files
# ------------------------------------------------------
@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

# ------------------------------------------------------
# 📌 Route: Health check
# ------------------------------------------------------
@app.route("/", methods=["GET"])
def health_check():
    return jsonify({"status": "Incident Reporting API is running", "incidents_count": len(incidents_db)})

# ------------------------------------------------------
# 📌 Run Flask
# ------------------------------------------------------
if __name__ == "__main__":
    print("🚀 Starting Incident Reporting API...")
    print("📡 API will be available at: http://localhost:5001")
    print("📋 Health check: http://localhost:5001/")
    print("📝 Submit incident: POST http://localhost:5001/api/incidents")
    print("📊 Get incidents: GET http://localhost:5001/api/incidents")
    app.run(debug=True, port=5001)
