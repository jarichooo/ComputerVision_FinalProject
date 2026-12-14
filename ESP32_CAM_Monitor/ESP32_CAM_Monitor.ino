#include "Arduino.h"
#include "esp_camera.h"
#include "esp_http_server.h"
#include <WiFi.h>

// ============================================================================
// 1. Wi-Fi Settings
//    Leave as-is (or leave blank) to automatically create a Wi-Fi hotspot:
//      SSID: ESP32-CAM-Monitor   Pass: 12345678   IP: 192.168.4.1
//    Or enter your home Wi-Fi credentials below to join your local network.
// ============================================================================
#if __has_include("secrets.h")
  #include "secrets.h"
#else
  const char *WIFI_SSID     = "YOUR_WIFI_NAME";
  const char *WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
#endif

const char *AP_SSID       = "ESP32-CAM-Monitor";
const char *AP_PASSWORD   = "12345678";

// ============================================================================
// 2. Pinout for AI-Thinker ESP32-CAM
// ============================================================================
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27

#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

#define FLASH_LED_GPIO     4   // Bright white flash LED (active HIGH)
#define STATUS_LED_GPIO   33   // Small red LED on back (active LOW)

// ============================================================================
// 3. Global Diagnostic State
// ============================================================================
static bool          g_cameraOk        = false;
static esp_err_t     g_cameraErr       = ESP_OK;
static uint16_t      g_sensorPid       = 0;
static bool          g_flashOn         = false;
static bool          g_isApMode        = false;
static String        g_currentSizeName = "vga";
static int           g_currentQuality  = 12;
static int           g_hmirror         = 0;
static int           g_vflip           = 0;
static unsigned long g_framesCaptured  = 0;

static httpd_handle_t g_controlHttpd = NULL;
static httpd_handle_t g_streamHttpd  = NULL;

#define PART_BOUNDARY "123456789000000000000987654321"
static const char *STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *STREAM_BOUNDARY     = "\r\n--" PART_BOUNDARY "\r\n";
static const char *STREAM_PART         = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

// ============================================================================
// 4. Helpers
// ============================================================================
static const char *sensorNameFromPid(uint16_t pid) {
  switch (pid) {
    case 0x26:   return "OV2640";
    case 0x3660: return "OV3660";
    case 0x5640: return "OV5640";
    case 0x77:   return "OV7725";
    case 0x96:   return "OV9650";
    default:     return "Unknown";
  }
}

static bool isValidJpeg(const uint8_t *buf, size_t len) {
  if (!buf || len < 4) return false;
  if (buf[0] != 0xFF || buf[1] != 0xD8) return false; // JPEG SOI

  size_t searchStart = (len > 16) ? (len - 16) : 2;
  for (size_t i = len - 1; i > searchStart; --i) {
    if (buf[i - 1] == 0xFF && buf[i] == 0xD9) {       // JPEG EOI
      return true;
    }
  }
  return false;
}

static void addCorsHeaders(httpd_req_t *req) {
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store, no-cache, must-revalidate");
}

// ============================================================================
// 5. Built-in Minimal Fallback Page (served directly at http://<ip>/)
// ============================================================================
static const char INDEX_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESP32-CAM Live Feed</title>
<style>
  body{margin:0;font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;display:flex;flex-direction:column;align-items:center;padding:16px}
  .card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:16px;max-width:720px;width:100%;box-sizing:border-box}
  h2{margin:0 0 12px;font-size:1.1rem}
  img{width:100%;border-radius:8px;background:#020617;min-height:240px;object-fit:contain;display:block}
  .row{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
  button,select{background:#334155;color:#f8fafc;border:1px solid #475569;border-radius:8px;padding:8px 12px;cursor:pointer;font-size:.9rem}
  button:hover{background:#475569}
  pre{background:#020617;padding:10px;border-radius:8px;overflow:auto;font-size:.8rem;margin:12px 0 0;color:#94a3b8}
</style>
</head>
<body>
  <div class="card">
    <h2>ESP32-CAM Quick View</h2>
    <img id="stream" alt="Camera Stream">
    <div class="row">
      <button onclick="toggleFlash()">Toggle Flash</button>
      <button onclick="runTest()">Run Self-Test</button>
      <select id="sz" onchange="setSize(this.value)">
        <option value="qvga">QVGA (320x240)</option>
        <option value="vga" selected>VGA (640x480)</option>
        <option value="svga">SVGA (800x600)</option>
        <option value="xga">XGA (1024x768)</option>
      </select>
    </div>
    <pre id="out">Loading diagnostics...</pre>
  </div>
<script>
  const host = window.location.hostname;
  document.getElementById('stream').src = `http://${host}:81/stream`;
  let flash = 0;
  async function loadStatus(){
    try{
      const r = await fetch('/status');
      const d = await r.json();
      flash = d.flash_on ? 1 : 0;
      document.getElementById('sz').value = d.framesize;
      document.getElementById('out').textContent = JSON.stringify(d, null, 2);
    }catch(e){}
  }
  async function toggleFlash(){
    flash = flash ? 0 : 1;
    await fetch(`/control?var=flash&val=${flash}`);
    loadStatus();
  }
  async function setSize(v){
    await fetch(`/control?var=framesize&val=${v}`);
    loadStatus();
  }
  async function runTest(){
    const r = await fetch('/test');
    document.getElementById('out').textContent = JSON.stringify(await r.json(), null, 2);
  }
  loadStatus();
  setInterval(loadStatus, 3000);
</script>
</body>
</html>
)rawliteral";

// ============================================================================
// 6. HTTP Handlers (Port 80: UI, Status, Capture, Self-Test, Control)
// ============================================================================
static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, INDEX_HTML, strlen(INDEX_HTML));
}

static esp_err_t status_handler(httpd_req_t *req) {
  addCorsHeaders(req);
  httpd_resp_set_type(req, "application/json");

  String ipStr = g_isApMode ? WiFi.softAPIP().toString() : WiFi.localIP().toString();
  int rssi = g_isApMode ? 0 : WiFi.RSSI();

  char json[640];
  snprintf(
      json, sizeof(json),
      "{"
      "\"mcu_ok\":true,"
      "\"chip_model\":\"%s\","
      "\"chip_rev\":%d,"
      "\"cpu_cores\":%d,"
      "\"cpu_mhz\":%u,"
      "\"free_heap\":%u,"
      "\"psram_found\":%s,"
      "\"psram_total\":%u,"
      "\"psram_free\":%u,"
      "\"camera_ok\":%s,"
      "\"camera_err\":%d,"
      "\"sensor_pid\":\"0x%02X\","
      "\"sensor_name\":\"%s\","
      "\"frames_captured\":%lu,"
      "\"flash_on\":%s,"
      "\"framesize\":\"%s\","
      "\"quality\":%d,"
      "\"hmirror\":%d,"
      "\"vflip\":%d,"
      "\"wifi_mode\":\"%s\","
      "\"ip\":\"%s\","
      "\"rssi\":%d,"
      "\"uptime_sec\":%lu"
      "}",
      ESP.getChipModel(),
      ESP.getChipRevision(),
      ESP.getChipCores(),
      ESP.getCpuFreqMHz(),
      ESP.getFreeHeap(),
      psramFound() ? "true" : "false",
      psramFound() ? ESP.getPsramSize() : 0,
      psramFound() ? ESP.getFreePsram() : 0,
      g_cameraOk ? "true" : "false",
      (int)g_cameraErr,
      g_sensorPid,
      g_cameraOk ? sensorNameFromPid(g_sensorPid) : "None",
      g_framesCaptured,
      g_flashOn ? "true" : "false",
      g_currentSizeName.c_str(),
      g_currentQuality,
      g_hmirror,
      g_vflip,
      g_isApMode ? "AP" : "STA",
      ipStr.c_str(),
      rssi,
      millis() / 1000UL);

  return httpd_resp_send(req, json, strlen(json));
}

static esp_err_t test_handler(httpd_req_t *req) {
  addCorsHeaders(req);
  httpd_resp_set_type(req, "application/json");

  char json[256];
  if (!g_cameraOk) {
    snprintf(json, sizeof(json),
             "{\"ok\":false,\"error\":\"Camera did not initialize (0x%x)\"}",
             (unsigned int)g_cameraErr);
    return httpd_resp_send(req, json, strlen(json));
  }

  unsigned long t0 = millis();
  camera_fb_t *fb = esp_camera_fb_get();
  unsigned long dt = millis() - t0;

  if (!fb) {
    snprintf(json, sizeof(json),
             "{\"ok\":false,\"error\":\"Frame capture returned NULL\"}");
    return httpd_resp_send(req, json, strlen(json));
  }

  g_framesCaptured++;
  bool valid = isValidJpeg(fb->buf, fb->len);
  snprintf(json, sizeof(json),
           "{\"ok\":%s,\"valid_jpeg\":%s,\"width\":%u,\"height\":%u,\"bytes\":%u,\"capture_ms\":%lu}",
           valid ? "true" : "false",
           valid ? "true" : "false",
           fb->width,
           fb->height,
           (unsigned int)fb->len,
           dt);

  esp_camera_fb_return(fb);
  return httpd_resp_send(req, json, strlen(json));
}

static esp_err_t capture_handler(httpd_req_t *req) {
  addCorsHeaders(req);
  if (!g_cameraOk) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  g_framesCaptured++;
  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Content-Disposition", "inline; filename=capture.jpg");
  esp_err_t res = httpd_resp_send(req, (const char *)fb->buf, fb->len);
  esp_camera_fb_return(fb);
  return res;
}

static esp_err_t control_handler(httpd_req_t *req) {
  addCorsHeaders(req);

  char query[128] = {0};
  char varName[32] = {0};
  char valStr[32] = {0};

  if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK ||
      httpd_query_key_value(query, "var", varName, sizeof(varName)) != ESP_OK ||
      httpd_query_key_value(query, "val", valStr, sizeof(valStr)) != ESP_OK) {
    httpd_resp_set_status(req, "400 Bad Request");
    return httpd_resp_send(req, "{\"ok\":false,\"error\":\"Missing var or val\"}", HTTPD_RESP_USE_STRLEN);
  }

  int res = 0;
  if (strcmp(varName, "flash") == 0) {
    g_flashOn = (atoi(valStr) != 0);
    digitalWrite(FLASH_LED_GPIO, g_flashOn ? HIGH : LOW);
  } else if (g_cameraOk) {
    sensor_t *s = esp_camera_sensor_get();
    if (!s) {
      res = -1;
    } else if (strcmp(varName, "framesize") == 0) {
      framesize_t fs = FRAMESIZE_VGA;
      if (strcmp(valStr, "qvga") == 0)      { fs = FRAMESIZE_QVGA; g_currentSizeName = "qvga"; }
      else if (strcmp(valStr, "vga") == 0)  { fs = FRAMESIZE_VGA;  g_currentSizeName = "vga";  }
      else if (strcmp(valStr, "svga") == 0) { fs = FRAMESIZE_SVGA; g_currentSizeName = "svga"; }
      else if (strcmp(valStr, "xga") == 0)  { fs = FRAMESIZE_XGA;  g_currentSizeName = "xga";  }
      else { res = -1; }
      if (res == 0) res = s->set_framesize(s, fs);
    } else if (strcmp(varName, "quality") == 0) {
      int q = constrain(atoi(valStr), 10, 63);
      g_currentQuality = q;
      res = s->set_quality(s, q);
    } else if (strcmp(varName, "hmirror") == 0) {
      g_hmirror = (atoi(valStr) != 0) ? 1 : 0;
      res = s->set_hmirror(s, g_hmirror);
    } else if (strcmp(varName, "vflip") == 0) {
      g_vflip = (atoi(valStr) != 0) ? 1 : 0;
      res = s->set_vflip(s, g_vflip);
    } else {
      res = -1;
    }
  } else {
    res = -1;
  }

  httpd_resp_set_type(req, "application/json");
  if (res != 0) {
    return httpd_resp_send(req, "{\"ok\":false}", HTTPD_RESP_USE_STRLEN);
  }
  return httpd_resp_send(req, "{\"ok\":true}", HTTPD_RESP_USE_STRLEN);
}

// ============================================================================
// 7. MJPEG Stream Handler (Port 81)
// ============================================================================
static esp_err_t stream_handler(httpd_req_t *req) {
  addCorsHeaders(req);
  if (!g_cameraOk) {
    httpd_resp_send_500(req);
    return ESP_FAIL;
  }

  esp_err_t res = httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
  if (res != ESP_OK) return res;

  char partBuf[64];
  while (true) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("[Stream] Camera capture failed");
      res = ESP_FAIL;
      break;
    }

    g_framesCaptured++;
    size_t hlen = snprintf(partBuf, sizeof(partBuf), STREAM_PART, (unsigned int)fb->len);

    res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY));
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, partBuf, hlen);
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);

    esp_camera_fb_return(fb);
    if (res != ESP_OK) break;
  }

  return res;
}

static void startWebServers() {
  // Server 1 (Port 80): Web UI, Diagnostics JSON, Capture, Controls
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 80;
  config.ctrl_port   = 32768;
  config.stack_size  = 8192;
  config.max_uri_handlers = 8;

  if (httpd_start(&g_controlHttpd, &config) == ESP_OK) {
    httpd_uri_t indexUri   = { "/",        HTTP_GET, index_handler,   NULL };
    httpd_uri_t statusUri  = { "/status",  HTTP_GET, status_handler,  NULL };
    httpd_uri_t testUri    = { "/test",    HTTP_GET, test_handler,    NULL };
    httpd_uri_t captureUri = { "/capture", HTTP_GET, capture_handler, NULL };
    httpd_uri_t controlUri = { "/control", HTTP_GET, control_handler, NULL };

    httpd_register_uri_handler(g_controlHttpd, &indexUri);
    httpd_register_uri_handler(g_controlHttpd, &statusUri);
    httpd_register_uri_handler(g_controlHttpd, &testUri);
    httpd_register_uri_handler(g_controlHttpd, &captureUri);
    httpd_register_uri_handler(g_controlHttpd, &controlUri);
  }

  // Server 2 (Port 81): Dedicated MJPEG Live Stream
  httpd_config_t streamConfig = HTTPD_DEFAULT_CONFIG();
  streamConfig.server_port = 81;
  streamConfig.ctrl_port   = 32769;
  streamConfig.stack_size  = 8192;

  if (httpd_start(&g_streamHttpd, &streamConfig) == ESP_OK) {
    httpd_uri_t streamUri = { "/stream", HTTP_GET, stream_handler, NULL };
    httpd_register_uri_handler(g_streamHttpd, &streamUri);
  }
}

// ============================================================================
// 8. Setup & Loop
// ============================================================================
void setup() {
  Serial.begin(115200);
  delay(1500);

  pinMode(FLASH_LED_GPIO, OUTPUT);
  pinMode(STATUS_LED_GPIO, OUTPUT);
  digitalWrite(FLASH_LED_GPIO, LOW);
  digitalWrite(STATUS_LED_GPIO, HIGH); // OFF (active LOW)

  Serial.println("\n================================================");
  Serial.println("      ESP32-CAM Hardware Self-Test & Stream");
  Serial.println("================================================");

  // --- Step 1: MCU & Memory ---
  Serial.println("\n[1/4] Microcontroller Check:");
  Serial.printf("  Chip Model : %s (rev %d)\n", ESP.getChipModel(), ESP.getChipRevision());
  Serial.printf("  CPU Cores  : %d @ %u MHz\n", ESP.getChipCores(), ESP.getCpuFreqMHz());
  Serial.printf("  Free Heap  : %u bytes\n", ESP.getFreeHeap());
  if (psramFound()) {
    Serial.printf("  PSRAM      : PASS (%u bytes total, %u bytes free)\n",
                  ESP.getPsramSize(), ESP.getFreePsram());
  } else {
    Serial.println("  PSRAM      : NOT DETECTED (falling back to QVGA in DRAM)");
  }

  // Brief flash pulse to confirm GPIO output works
  digitalWrite(FLASH_LED_GPIO, HIGH);
  delay(40);
  digitalWrite(FLASH_LED_GPIO, LOW);

  // --- Step 2: Camera Initialization ---
  Serial.println("\n[2/4] Camera Initialization:");
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.jpeg_quality = g_currentQuality;

  if (psramFound()) {
    config.frame_size  = FRAMESIZE_VGA;
    config.fb_count    = 2;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode   = CAMERA_GRAB_LATEST;
    g_currentSizeName  = "vga";
  } else {
    config.frame_size  = FRAMESIZE_QVGA;
    config.fb_count    = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
    config.grab_mode   = CAMERA_GRAB_WHEN_EMPTY;
    g_currentSizeName  = "qvga";
  }

  g_cameraErr = esp_camera_init(&config);
  if (g_cameraErr == ESP_OK) {
    g_cameraOk = true;
    sensor_t *s = esp_camera_sensor_get();
    if (s) {
      g_sensorPid = s->id.PID;
    }
    Serial.printf("  Camera Init: PASS (Sensor: %s, PID: 0x%02X)\n",
                  sensorNameFromPid(g_sensorPid), g_sensorPid);

    // Boot frame capture self-test
    unsigned long t0 = millis();
    camera_fb_t *fb = esp_camera_fb_get();
    unsigned long dt = millis() - t0;
    if (fb) {
      g_framesCaptured++;
      bool valid = isValidJpeg(fb->buf, fb->len);
      Serial.printf("  Boot Frame : %s (%ux%u, %u bytes, %lu ms)\n",
                    valid ? "PASS (valid JPEG)" : "WARN (invalid JPEG markers)",
                    fb->width, fb->height, (unsigned int)fb->len, dt);
      esp_camera_fb_return(fb);
    } else {
      Serial.println("  Boot Frame : FAIL (returned NULL)");
    }
  } else {
    g_cameraOk = false;
    Serial.printf("  Camera Init: FAIL (error 0x%x)\n", (unsigned int)g_cameraErr);
    Serial.println("  Tip: Reseat the ribbon cable and check 5V power supply.");
  }

  // --- Step 3: Wi-Fi Setup (Station with automatic Hotspot fallback) ---
  Serial.println("\n[3/4] Network Setup:");
  bool hasCredentials = (strlen(WIFI_SSID) > 0 && strcmp(WIFI_SSID, "YOUR_WIFI_NAME") != 0);

  if (hasCredentials) {
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    Serial.printf("  Connecting to Wi-Fi '%s'", WIFI_SSID);

    unsigned long startAttempt = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - startAttempt < 12000) {
      delay(400);
      Serial.print(".");
    }
    Serial.println();
  }

  if (WiFi.status() == WL_CONNECTED) {
    g_isApMode = false;
    Serial.printf("  Wi-Fi Mode : Station (connected)\n");
    Serial.printf("  IP Address : %s\n", WiFi.localIP().toString().c_str());
  } else {
    g_isApMode = true;
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASSWORD);
    Serial.println("  Wi-Fi Mode : Access Point (Hotspot fallback)");
    Serial.printf("  Hotspot    : SSID='%s'  Password='%s'\n", AP_SSID, AP_PASSWORD);
    Serial.printf("  IP Address : %s\n", WiFi.softAPIP().toString().c_str());
  }

  // --- Step 4: Start Web & Stream Servers ---
  Serial.println("\n[4/4] Starting Servers:");
  startWebServers();

  String ip = g_isApMode ? WiFi.softAPIP().toString() : WiFi.localIP().toString();
  Serial.printf("  Quick Web UI : http://%s/\n", ip.c_str());
  Serial.printf("  Live Stream  : http://%s:81/stream\n", ip.c_str());
  Serial.printf("  Diagnostics  : http://%s/status\n", ip.c_str());
  Serial.println("  Or open viewer.html in your browser and enter the IP above.");
  Serial.println("================================================\n");
}

void loop() {
  // Heartbeat LED on rear red LED:
  //   Slow blink (every 2s) = healthy
  //   Fast blink (every 0.3s) = camera init failed
  if (g_cameraOk) {
    digitalWrite(STATUS_LED_GPIO, LOW);
    delay(80);
    digitalWrite(STATUS_LED_GPIO, HIGH);
    delay(1920);
  } else {
    digitalWrite(STATUS_LED_GPIO, LOW);
    delay(150);
    digitalWrite(STATUS_LED_GPIO, HIGH);
    delay(150);
  }
}
