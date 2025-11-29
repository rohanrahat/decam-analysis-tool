"""
Debug script to test CORRECT Legacy Survey tile URLs (AWS S3)
"""

import urllib.request
import urllib.error

print("Testing CORRECTED tile URLs (AWS S3)...")
print("="*60)

# Test tiles for your NGC 1553 field (southern sky)
test_cases = [
    ("DR9 South (your field)", "https://s3.us-west-2.amazonaws.com/dr9-south.legacysurvey.org/7/83/84.jpg"),
    ("DR10 South (your field)", "https://s3.us-west-2.amazonaws.com/dr10-south.legacysurvey.org/7/83/84.jpg"),
    ("DR9 North (test)", "https://s3.us-west-2.amazonaws.com/dr9.legacysurvey.org/7/50/50.jpg"),
]

for name, url in test_cases:
    print(f"\n{name}")
    print(f"URL: {url}")
    
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            content = response.read()
            content_type = response.headers.get('Content-Type', 'unknown')
            
            print(f"  ✓ Response received")
            print(f"  Content-Type: {content_type}")
            print(f"  Size: {len(content):,} bytes")
            
            # Check if it's actually an image
            if content_type.startswith('image'):
                print(f"  ✅ SUCCESS - Valid JPEG image!")
            else:
                print(f"  ❌ FAIL - Not an image")
                print(f"  First 200 chars: {content[:200]}")
                
    except urllib.error.HTTPError as e:
        print(f"  ❌ HTTP Error {e.code}: {e.reason}")
        if e.code == 404:
            print(f"     (Tile doesn't exist - may be outside survey coverage)")
    except Exception as e:
        print(f"  ❌ Error: {e}")

print("\n" + "="*60)
print("CONCLUSION:")
print("If you see '✅ SUCCESS' above, the tiles are working!")
print("If 404 errors, your field may be outside survey footprint.")
