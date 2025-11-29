"""
Debug script to check what Legacy Survey tiles are returning
"""

import urllib.request
import urllib.error

# Test a single tile for your NGC 1553 field
test_tiles = [
    ("ls-dr9", 7, 83, 84),   # Your field
    ("ls-dr10", 7, 83, 84),  # Try DR10
    ("ls-dr9", 7, 50, 50),   # Northern sky (should work)
]

for layer, zoom, x, y in test_tiles:
    url = f"https://www.legacysurvey.org/viewer/jpeg-tiles/{layer}/1/{zoom}/{x}/{y}.jpg"
    
    print(f"\nTesting: {layer} tile {zoom}/{x}/{y}")
    print(f"URL: {url}")
    
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            content = response.read()
            content_type = response.headers.get('Content-Type', 'unknown')
            
            print(f"  ✓ Response received")
            print(f"  Content-Type: {content_type}")
            print(f"  Size: {len(content)} bytes")
            
            # Check if it's actually an image
            if content_type.startswith('image'):
                print(f"  ✓ Valid image!")
            else:
                # It's probably an error page
                print(f"  ✗ NOT an image - probably error HTML")
                print(f"  First 200 chars: {content[:200]}")
                
    except urllib.error.HTTPError as e:
        print(f"  ✗ HTTP Error {e.code}: {e.reason}")
    except urllib.error.URLError as e:
        print(f"  ✗ URL Error: {e.reason}")
    except Exception as e:
        print(f"  ✗ Error: {e}")

print("\n" + "="*60)
print("DIAGNOSIS:")
print("="*60)
print("If tiles return HTML instead of images, the region may not")
print("have coverage in that survey layer. Try:")
print("  1. Different layer (ls-dr10, decals-dr7, des-dr1)")
print("  2. Check coverage at: https://www.legacysurvey.org/viewer/")
print("  3. Your field may be outside survey footprint")
