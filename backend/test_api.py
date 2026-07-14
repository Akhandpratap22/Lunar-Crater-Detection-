import requests

url = "http://localhost:8000/api/process-dem"

# We'll create a tiny valid 1x1 GIF to test the endpoint.
# A standard 1x1 transparent GIF:
gif_data = b'GIF89a\x01\x00\x01\x00\x80\x00\x00\xff\xff\xff\x00\x00\x00!\xf9\x04\x01\x00\x00\x00\x00,\x00\x00\x00\x00\x01\x00\x01\x00\x00\x02\x02D\x01\x00;'

with open("test_dem.gif", "wb") as f:
    f.write(gif_data)

with open("test_dem.gif", "rb") as f:
    files = {"dem_file": ("test_dem.gif", f, "image/gif")}
    response = requests.post(url, files=files)

print("Status Code:", response.status_code)
print("Response JSON:", response.json())
