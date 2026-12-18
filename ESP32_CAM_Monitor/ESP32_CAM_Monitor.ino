/*
 * ESP32-CAM Thin Robot Node (AI-Thinker + DRV8833)
 * ----------------------------------------------------------------------------
 * Designed to offload all AI perception & HTML viewing to the laptop backend
 * server (vision_server/server.py running SegFormer-B0 floor_seg_b0.onnx).
 *
 * Responsibilities on ESP32-CAM (minimal CPU/RAM overhead):
 *   1. Stream low-latency QVGA (320x240) MJPEG on Port 81 (/stream)
 *   2. Receive real-time steering/motor commands on UDP Port 4210
 *      - Formats accepted:
 *          "<left_pwm>,<right_pwm>"            e.g. "170,-170"
 *          "<ACTION>:<left_pwm>,<right_pwm>"   e.g. "TURN_LEFT:-155,155"
 *          "F" | "B" | "L" | "R" | "S" | "STOP"
 *   3. Drive DRV8833 via silent 20 kHz PWM on soldered pins:
 *          IN1 -> GPIO 12 (Left motor pair)
 *          IN2 -> GPIO 13 (Left motor pair)
 *          IN3 -> GPIO 14 (Right motor pair)
 *          IN4 -> GPIO 15 (Right motor pair)
 *   4. Enforce a 400 ms safety watchdog + direction-reversal deadtime to
 *      prevent brownouts and runaway motors.
 *   5. Keep Station + AP Hotspot fallback ("ESP32-CAM-Monitor" @ 192.168.4.1)
 *      and lightweight JSON endpoints on Port 80 (/status, /control, /motor).
 */

#include "Arduino.h"
#include "esp_camera.h"
#include "esp_http_server.h"
#include <ESPmDNS.h>
#include <WiFi.h>
#include <WiFiUdp.h>

// ============================================================================
// 1. Network Settings (Station + Automatic Hotspot Fallback)
// ============================================================================
#define FORCE_AP_MODE false  // Set true at demos to boot straight into Hotspot (192.168.4.1)

#if __has_include("secrets.h")
  #include "secrets.h"
#else
  const char *WIFI_SSID     = "YOUR_WIFI_NAME";
  const char *WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
#endif

static const char *AP_SSID     = "ESP32-CAM-Monitor";
static const char *AP_PASSWORD = "12345678";
static const char *MDNS_HOST   = "esp32-robot";  // Reachable as http://esp32-robot.local on shared Wi-Fi

// ============================================================================
// 2. AI-Thinker ESP32-CAM Camera Pinout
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

#define FLASH_LED_GPIO     4   // Bright white LED (active HIGH)
#define STATUS_LED_GPIO   33   // Rear red LED (active LOW)

// ============================================================================
// 3. DRV8833 Soldered Pinout & Tuning
//    NOTE: Do NOT insert an SD card (SD slot shares GPIO 12, 13, 14, 15).
//    NOTE: GPIO 12 is a boot-strapping pin (must stay LOW at boot; DRV8833
//          inputs have internal pull-downs).
// ============================================================================
#define DRV_IN1_GPIO          12   // Left pair  (Channel A - IN1)
#define DRV_IN2_GPIO          13   // Left pair  (Channel A - IN2)
#define DRV_IN3_GPIO          14   // Right pair (Channel B - IN3)
#define DRV_IN4_GPIO          15   // Right pair (Channel B - IN4)

#define SWAP_LEFT_RIGHT       false  // Set true if Left/Right channels are wired swapped
#define INVERT_LEFT_MOTOR     false  // Set true if Left wheels spin backwards on positive PWM
#define INVERT_RIGHT_MOTOR    false  // Set true if Right wheels spin backwards on positive PWM

#define MOTOR_PWM_FREQ        20000  // 20 kHz silent PWM
#define MOTOR_PWM_RES_BITS    8      // 0..255 duty
#define MOTOR_DEFAULT_PWM     165    // Used for shorthand F/B/L/R commands
#define MOTOR_REV_DEADTIME_MS 45     // Brief coast when flipping direction (prevents brownout spikes)
#define MOTOR_WATCHDOG_MS     400    // Auto-stop if no UDP/HTTP command arrives within 400 ms
#define MOTOR_UDP_PORT        4210

// Camera XCLK uses LEDC_TIMER_0 / LEDC_CHANNEL_0.
// Channels 2..5 use Timer 1 & Timer 2 -> zero conflict with OV2640 XCLK.
#define LEDC_CH_IN1           2
#define LEDC_CH_IN2           3
#define LEDC_CH_IN3           4
#define LEDC_CH_IN4           5

// ============================================================================
// 4. Runtime State
// ============================================================================
static bool           g_cameraOk        = false;
static esp_err_t      g_cameraErr       = ESP_OK;
static uint16_t       g_sensorPid       = 0;
static bool           g_flashOn         = false;
static bool           g_isApMode        = false;
static const char    *g_sizeName        = "qvga";
static int            g_quality         = 16;
static int            g_hmirror         = 0;
static int            g_vflip           = 0;
static unsigned long  g_framesSent      = 0;

static WiFiUDP        g_udp;
static int            g_targetLeft      = 0;
static int            g_targetRight     = 0;
static int            g_appliedLeft     = 0;
static int            g_appliedRight    = 0;
static unsigned long  g_leftDeadUntil   = 0;
static unsigned long  g_rightDeadUntil  = 0;
static unsigned long  g_lastCmdMs       = 0;
static unsigned long  g_udpPacketsRx    = 0;
static bool           g_watchdogTripped = false;
static char           g_lastAction[24]  = "STOP";

static unsigned long  g_lastLedMs       = 0;
static bool           g_ledOn           = false;

static httpd_handle_t g_ctrlHttpd       = NULL;
static httpd_handle_t g_streamHttpd     = NULL;

#define PART_BOUNDARY "123456789000000000000987654321"
static const char *STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *STREAM_BOUNDARY     = "\r\n--" PART_BOUNDARY "\r\n";
static const char *STREAM_PART         = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

// ============================================================================
// 5. DRV8833 PWM Helpers (Arduino-ESP32 2.x and 3.x compatible)
// ============================================================================
static void pwmAttach(uint8_t pin, uint8_t ch) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttachChannel(pin, MOTOR_PWM_FREQ, MOTOR_PWM_RES_BITS, ch);
  ledcWriteChannel(ch, 0);
#else
  ledcSetup(ch, MOTOR_PWM_FREQ, MOTOR_PWM_RES_BITS);
  ledcAttachPin(pin, ch);
  ledcWrite(ch, 0);
#endif
}

static inline void pwmWriteCh(uint8_t ch, uint8_t duty) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWriteChannel(ch, duty);
#else
  ledcWrite(ch, duty);
#endif
}

static void applyHalfBridge(uint8_t chA, uint8_t chB, int pwm, bool invert) {
  int v = constrain(pwm, -255, 255);
  if (invert) v = -v;
  if (v > 0) {
    pwmWriteCh(chA, (uint8_t)v);
    pwmWriteCh(chB, 0);
  } else if (v < 0) {
    pwmWriteCh(chA, 0);
    pwmWriteCh(chB, (uint8_t)(-v));
  } else {
    pwmWriteCh(chA, 0);
    pwmWriteCh(chB, 0);
  }
}

static void updateMotorOutputs() {
  unsigned long now = millis();

  // Left channel (IN1 / IN2) with direction-flip coast deadtime
  if ((g_appliedLeft > 0 && g_targetLeft < 0) || (g_appliedLeft < 0 && g_targetLeft > 0)) {
    g_leftDeadUntil = now + MOTOR_REV_DEADTIME_MS;
    g_appliedLeft = 0;
    applyHalfBridge(LEDC_CH_IN1, LEDC_CH_IN2, 0, INVERT_LEFT_MOTOR);
  } else if (now >= g_leftDeadUntil && g_appliedLeft != g_targetLeft) {
    g_appliedLeft = g_targetLeft;
    applyHalfBridge(LEDC_CH_IN1, LEDC_CH_IN2, g_appliedLeft, INVERT_LEFT_MOTOR);
  }

  // Right channel (IN3 / IN4) with direction-flip coast deadtime
  if ((g_appliedRight > 0 && g_targetRight < 0) || (g_appliedRight < 0 && g_targetRight > 0)) {
    g_rightDeadUntil = now + MOTOR_REV_DEADTIME_MS;
    g_appliedRight = 0;
    applyHalfBridge(LEDC_CH_IN3, LEDC_CH_IN4, 0, INVERT_RIGHT_MOTOR);
  } else if (now >= g_rightDeadUntil && g_appliedRight != g_targetRight) {
    g_appliedRight = g_targetRight;
    applyHalfBridge(LEDC_CH_IN3, LEDC_CH_IN4, g_appliedRight, INVERT_RIGHT_MOTOR);
  }
}

static void setMotorTarget(int leftPwm, int rightPwm, const char *actionLabel) {
  int l = constrain(leftPwm, -255, 255);
  int r = constrain(rightPwm, -255, 255);
  if (SWAP_LEFT_RIGHT) {
    int tmp = l; l = r; r = tmp;
  }
  g_targetLeft  = l;
  g_targetRight = r;
  if (actionLabel && actionLabel[0]) {
    strncpy(g_lastAction, actionLabel, sizeof(g_lastAction) - 1);
    g_lastAction[sizeof(g_lastAction) - 1] = '\0';
  }
  updateMotorOutputs();
}

static void stopMotorsImmediate(const char *reason) {
  g_targetLeft   = 0;
  g_targetRight  = 0;
  g_appliedLeft  = 0;
  g_appliedRight = 0;
  applyHalfBridge(LEDC_CH_IN1, LEDC_CH_IN2, 0, INVERT_LEFT_MOTOR);
  applyHalfBridge(LEDC_CH_IN3, LEDC_CH_IN4, 0, INVERT_RIGHT_MOTOR);
  strncpy(g_lastAction, reason, sizeof(g_lastAction) - 1);
  g_lastAction[sizeof(g_lastAction) - 1] = '\0';
}

static void initMotors() {
  pwmAttach(DRV_IN1_GPIO, LEDC_CH_IN1);
  pwmAttach(DRV_IN2_GPIO, LEDC_CH_IN2);
  pwmAttach(DRV_IN3_GPIO, LEDC_CH_IN3);
  pwmAttach(DRV_IN4_GPIO, LEDC_CH_IN4);
  stopMotorsImmediate("STOP");
}

// Parse shorthand single-word command ("F","B","L","R","S","STOP")
static bool parseNamedCommand(const char *cmd, int &outL, int &outR, const char *&outLabel) {
  if (strcasecmp(cmd, "F") == 0 || strcasecmp(cmd, "FORWARD") == 0) {
    outL = MOTOR_DEFAULT_PWM; outR = MOTOR_DEFAULT_PWM; outLabel = "FORWARD"; return true;
  }
  if (strcasecmp(cmd, "B") == 0 || strcasecmp(cmd, "REVERSE") == 0) {
    outL = -MOTOR_DEFAULT_PWM; outR = -MOTOR_DEFAULT_PWM; outLabel = "REVERSE"; return true;
  }
  if (strcasecmp(cmd, "L") == 0 || strcasecmp(cmd, "LEFT") == 0 || strcasecmp(cmd, "TURN_LEFT") == 0) {
    outL = -MOTOR_DEFAULT_PWM; outR = MOTOR_DEFAULT_PWM; outLabel = "TURN_LEFT"; return true;
  }
  if (strcasecmp(cmd, "R") == 0 || strcasecmp(cmd, "RIGHT") == 0 || strcasecmp(cmd, "TURN_RIGHT") == 0) {
    outL = MOTOR_DEFAULT_PWM; outR = -MOTOR_DEFAULT_PWM; outLabel = "TURN_RIGHT"; return true;
  }
  if (strcasecmp(cmd, "S") == 0 || strcasecmp(cmd, "STOP") == 0) {
    outL = 0; outR = 0; outLabel = "STOP"; return true;
  }
  return false;
}

static void pollMotorUdp() {
  char buf[64];
  bool gotValid = false;
  int latestL = 0, latestR = 0;
  char latestAction[24] = "UDP";

  // Drain all queued UDP packets and execute only the freshest instruction
  while (g_udp.parsePacket() > 0) {
    int n = g_udp.read(buf, sizeof(buf) - 1);
    if (n <= 0) continue;
    buf[n] = '\0';

    // Trim trailing CR/LF/spaces
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || buf[n - 1] == ' ')) {
      buf[--n] = '\0';
    }
    if (n == 0) continue;

    // Auto-discovery probe from any teammate's laptop server
    if (strcmp(buf, "DISCOVER_ESP32_ROBOT") == 0) {
      String ipStr = g_isApMode ? WiFi.softAPIP().toString() : WiFi.localIP().toString();
      char reply[64];
      snprintf(reply, sizeof(reply), "ESP32_ROBOT:%s:81:%d", ipStr.c_str(), MOTOR_UDP_PORT);
      g_udp.beginPacket(g_udp.remoteIP(), g_udp.remotePort());
      g_udp.print(reply);
      g_udp.endPacket();
      continue;
    }

    int l = 0, r = 0;
    char *colon = strchr(buf, ':');
    if (colon != NULL) {
      // Format: "ACTION:left_pwm,right_pwm" (e.g. "TURN_LEFT:-155,155")
      *colon = '\0';
      if (sscanf(colon + 1, "%d,%d", &l, &r) == 2) {
        latestL = l;
        latestR = r;
        strncpy(latestAction, buf, sizeof(latestAction) - 1);
        latestAction[sizeof(latestAction) - 1] = '\0';
        gotValid = true;
        g_udpPacketsRx++;
      }
    } else if (sscanf(buf, "%d,%d", &l, &r) == 2) {
      // Format: "left_pwm,right_pwm"
      latestL = l;
      latestR = r;
      if (l == 0 && r == 0) strcpy(latestAction, "STOP");
      else if (l < 0 && r < 0) strcpy(latestAction, "REVERSE");
      else if (l < 0 && r > 0) strcpy(latestAction, "TURN_LEFT");
      else if (l > 0 && r < 0) strcpy(latestAction, "TURN_RIGHT");
      else strcpy(latestAction, "FORWARD");
      gotValid = true;
      g_udpPacketsRx++;
    } else {
      const char *lbl = "STOP";
      if (parseNamedCommand(buf, l, r, lbl)) {
        latestL = l;
        latestR = r;
        strncpy(latestAction, lbl, sizeof(latestAction) - 1);
        latestAction[sizeof(latestAction) - 1] = '\0';
        gotValid = true;
        g_udpPacketsRx++;
      }
    }
  }

  if (gotValid) {
    g_lastCmdMs = millis();
    g_watchdogTripped = false;
    if (latestL == 0 && latestR == 0) {
      stopMotorsImmediate(latestAction);
    } else {
      setMotorTarget(latestL, latestR, latestAction);
    }
  }
}

static void checkMotorWatchdog() {
  if ((g_targetLeft != 0 || g_targetRight != 0 || g_appliedLeft != 0 || g_appliedRight != 0) &&
      (millis() - g_lastCmdMs > MOTOR_WATCHDOG_MS)) {
    stopMotorsImmediate("WATCHDOG_STOP");
    g_watchdogTripped = true;
  }
}

// ============================================================================
// 6. Lightweight HTTP Endpoints (Port 80) + Dedicated MJPEG Stream (Port 81)
// ============================================================================
static void addCorsHeaders(httpd_req_t *req) {
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store, no-cache, must-revalidate");
}

static const char INFO_HTML[] PROGMEM = R"rawliteral(<!DOCTYPE html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESP32-CAM Robot Node</title>
<style>body{margin:0;padding:18px;font-family:system-ui,sans-serif;background:#0b1120;color:#e2e8f0}
.box{max-width:560px;margin:auto;background:#111827;border:1px solid #1f2937;border-radius:12px;padding:16px}
img{width:100%;border-radius:8px;background:#020617;margin:10px 0}
.row{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}
button{padding:8px 12px;border-radius:8px;border:1px solid #334155;background:#1e293b;color:#f8fafc;cursor:pointer}
button.stop{background:#7f1d1d;border-color:#ef4444}
pre{background:#020617;padding:10px;border-radius:8px;font-size:.78rem;overflow:auto;color:#93c5fd}</style></head>
<body><div class="box">
<h3>ESP32-CAM Robot Node (Thin Streamer + DRV8833)</h3>
<p style="font-size:.85rem;color:#94a3b8">AI perception viewer runs on your backend server at <b>http://localhost:8000</b>.</p>
<img id="s" alt="Raw Stream">
<div class="row">
  <button onclick="m('F')">Fwd</button><button onclick="m('L')">Left</button>
  <button class="stop" onclick="m('S')">STOP</button>
  <button onclick="m('R')">Right</button><button onclick="m('B')">Rev</button>
  <button onclick="fetch('/control?var=flash&val='+(f^=1))">Flash</button>
</div>
<pre id="o">Loading...</pre></div>
<script>
let f=0;
document.getElementById('s').src=`http://${location.hostname}:81/stream`;
const m=c=>fetch('/motor?cmd='+c).then(u);
const u=()=>fetch('/status').then(r=>r.json()).then(d=>document.getElementById('o').textContent=JSON.stringify(d,null,2)).catch(()=>{});
u();setInterval(u,1500);
</script></body></html>)rawliteral";

static esp_err_t index_handler(httpd_req_t *req) {
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, INFO_HTML, strlen(INFO_HTML));
}

static esp_err_t status_handler(httpd_req_t *req) {
  addCorsHeaders(req);
  httpd_resp_set_type(req, "application/json");

  String ipStr = g_isApMode ? WiFi.softAPIP().toString() : WiFi.localIP().toString();
  char json[512];
  snprintf(
      json, sizeof(json),
      "{"
      "\"camera_ok\":%s,"
      "\"frames_sent\":%lu,"
      "\"framesize\":\"%s\","
      "\"quality\":%d,"
      "\"wifi_mode\":\"%s\","
      "\"ip\":\"%s\","
      "\"rssi\":%d,"
      "\"free_heap\":%u,"
      "\"psram_free\":%u,"
      "\"action\":\"%s\","
      "\"motor_left\":%d,"
      "\"motor_right\":%d,"
      "\"udp_port\":%d,"
      "\"udp_packets\":%lu,"
      "\"watchdog_tripped\":%s,"
      "\"uptime_sec\":%lu"
      "}",
      g_cameraOk ? "true" : "false",
      g_framesSent,
      g_sizeName,
      g_quality,
      g_isApMode ? "AP" : "STA",
      ipStr.c_str(),
      g_isApMode ? 0 : WiFi.RSSI(),
      ESP.getFreeHeap(),
      psramFound() ? ESP.getFreePsram() : 0,
      g_lastAction,
      g_appliedLeft,
      g_appliedRight,
      MOTOR_UDP_PORT,
      g_udpPacketsRx,
      g_watchdogTripped ? "true" : "false",
      millis() / 1000UL);
  return httpd_resp_send(req, json, strlen(json));
}

static esp_err_t control_handler(httpd_req_t *req) {
  addCorsHeaders(req);
  httpd_resp_set_type(req, "application/json");

  char query[96] = {0}, varName[24] = {0}, valStr[24] = {0};
  if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK ||
      httpd_query_key_value(query, "var", varName, sizeof(varName)) != ESP_OK ||
      httpd_query_key_value(query, "val", valStr, sizeof(valStr)) != ESP_OK) {
    httpd_resp_set_status(req, "400 Bad Request");
    return httpd_resp_send(req, "{\"ok\":false}", HTTPD_RESP_USE_STRLEN);
  }

  int res = 0;
  if (strcmp(varName, "flash") == 0) {
    g_flashOn = (atoi(valStr) != 0);
    digitalWrite(FLASH_LED_GPIO, g_flashOn ? HIGH : LOW);
  } else if (g_cameraOk) {
    sensor_t *s = esp_camera_sensor_get();
    if (!s) res = -1;
    else if (strcmp(varName, "framesize") == 0) {
      if (strcmp(valStr, "qvga") == 0)      { res = s->set_framesize(s, FRAMESIZE_QVGA); g_sizeName = "qvga"; }
      else if (strcmp(valStr, "vga") == 0)  { res = s->set_framesize(s, FRAMESIZE_VGA);  g_sizeName = "vga";  }
      else res = -1;
    } else if (strcmp(varName, "quality") == 0) {
      g_quality = constrain(atoi(valStr), 10, 63);
      res = s->set_quality(s, g_quality);
    } else if (strcmp(varName, "hmirror") == 0) {
      g_hmirror = atoi(valStr) ? 1 : 0;
      res = s->set_hmirror(s, g_hmirror);
    } else if (strcmp(varName, "vflip") == 0) {
      g_vflip = atoi(valStr) ? 1 : 0;
      res = s->set_vflip(s, g_vflip);
    } else res = -1;
  } else {
    res = -1;
  }
  return httpd_resp_send(req, res == 0 ? "{\"ok\":true}" : "{\"ok\":false}", HTTPD_RESP_USE_STRLEN);
}

static esp_err_t motor_handler(httpd_req_t *req) {
  addCorsHeaders(req);
  httpd_resp_set_type(req, "application/json");

  char query[96] = {0}, cmdStr[20] = {0}, lStr[12] = {0}, rStr[12] = {0}, stopStr[8] = {0};
  if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK) {
    httpd_resp_set_status(req, "400 Bad Request");
    return httpd_resp_send(req, "{\"ok\":false}", HTTPD_RESP_USE_STRLEN);
  }

  if (httpd_query_key_value(query, "stop", stopStr, sizeof(stopStr)) == ESP_OK && atoi(stopStr) != 0) {
    stopMotorsImmediate("STOP");
    g_watchdogTripped = false;
  } else if (httpd_query_key_value(query, "cmd", cmdStr, sizeof(cmdStr)) == ESP_OK) {
    int l = 0, r = 0;
    const char *lbl = "STOP";
    if (!parseNamedCommand(cmdStr, l, r, lbl)) {
      httpd_resp_set_status(req, "400 Bad Request");
      return httpd_resp_send(req, "{\"ok\":false,\"error\":\"Use F/B/L/R/S\"}", HTTPD_RESP_USE_STRLEN);
    }
    g_lastCmdMs = millis();
    g_watchdogTripped = false;
    if (l == 0 && r == 0) stopMotorsImmediate(lbl);
    else setMotorTarget(l, r, lbl);
  } else if (httpd_query_key_value(query, "l", lStr, sizeof(lStr)) == ESP_OK &&
             httpd_query_key_value(query, "r", rStr, sizeof(rStr)) == ESP_OK) {
    g_lastCmdMs = millis();
    g_watchdogTripped = false;
    setMotorTarget(atoi(lStr), atoi(rStr), "HTTP_PWM");
  } else {
    httpd_resp_set_status(req, "400 Bad Request");
    return httpd_resp_send(req, "{\"ok\":false}", HTTPD_RESP_USE_STRLEN);
  }

  char json[112];
  snprintf(json, sizeof(json), "{\"ok\":true,\"action\":\"%s\",\"left\":%d,\"right\":%d}",
           g_lastAction, g_targetLeft, g_targetRight);
  return httpd_resp_send(req, json, strlen(json));
}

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
      res = ESP_FAIL;
      break;
    }

    g_framesSent++;
    size_t hlen = snprintf(partBuf, sizeof(partBuf), STREAM_PART, (unsigned int)fb->len);
    res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY));
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, partBuf, hlen);
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);

    esp_camera_fb_return(fb);
    if (res != ESP_OK) break;
  }
  return res;
}

static void startServers() {
  httpd_config_t ctrlCfg = HTTPD_DEFAULT_CONFIG();
  ctrlCfg.server_port = 80;
  ctrlCfg.ctrl_port   = 32768;
  ctrlCfg.stack_size  = 6144;
  ctrlCfg.max_uri_handlers = 6;

  if (httpd_start(&g_ctrlHttpd, &ctrlCfg) == ESP_OK) {
    httpd_uri_t uIndex   = { "/",        HTTP_GET, index_handler,   NULL };
    httpd_uri_t uStatus  = { "/status",  HTTP_GET, status_handler,  NULL };
    httpd_uri_t uControl = { "/control", HTTP_GET, control_handler, NULL };
    httpd_uri_t uMotor   = { "/motor",   HTTP_GET, motor_handler,   NULL };
    httpd_register_uri_handler(g_ctrlHttpd, &uIndex);
    httpd_register_uri_handler(g_ctrlHttpd, &uStatus);
    httpd_register_uri_handler(g_ctrlHttpd, &uControl);
    httpd_register_uri_handler(g_ctrlHttpd, &uMotor);
  }

  httpd_config_t streamCfg = HTTPD_DEFAULT_CONFIG();
  streamCfg.server_port = 81;
  streamCfg.ctrl_port   = 32769;
  streamCfg.stack_size  = 6144;

  if (httpd_start(&g_streamHttpd, &streamCfg) == ESP_OK) {
    httpd_uri_t uStream = { "/stream", HTTP_GET, stream_handler, NULL };
    httpd_register_uri_handler(g_streamHttpd, &uStream);
  }

  g_udp.begin(MOTOR_UDP_PORT);
}

// ============================================================================
// 7. Setup & Ultra-Low-Latency Non-Blocking Loop
// ============================================================================
void setup() {
  Serial.begin(115200);
  delay(800);

  pinMode(FLASH_LED_GPIO, OUTPUT);
  pinMode(STATUS_LED_GPIO, OUTPUT);
  digitalWrite(FLASH_LED_GPIO, LOW);
  digitalWrite(STATUS_LED_GPIO, HIGH); // OFF (active LOW)

  // 1. Initialize Camera FIRST so XCLK claims LEDC_TIMER_0 / LEDC_CHANNEL_0
  camera_config_t cfg = {};
  cfg.ledc_channel = LEDC_CHANNEL_0;
  cfg.ledc_timer   = LEDC_TIMER_0;
  cfg.pin_d0       = Y2_GPIO_NUM;
  cfg.pin_d1       = Y3_GPIO_NUM;
  cfg.pin_d2       = Y4_GPIO_NUM;
  cfg.pin_d3       = Y5_GPIO_NUM;
  cfg.pin_d4       = Y6_GPIO_NUM;
  cfg.pin_d5       = Y7_GPIO_NUM;
  cfg.pin_d6       = Y8_GPIO_NUM;
  cfg.pin_d7       = Y9_GPIO_NUM;
  cfg.pin_xclk     = XCLK_GPIO_NUM;
  cfg.pin_pclk     = PCLK_GPIO_NUM;
  cfg.pin_vsync    = VSYNC_GPIO_NUM;
  cfg.pin_href     = HREF_GPIO_NUM;
  cfg.pin_sscb_sda = SIOD_GPIO_NUM;
  cfg.pin_sscb_scl = SIOC_GPIO_NUM;
  cfg.pin_pwdn     = PWDN_GPIO_NUM;
  cfg.pin_reset    = RESET_GPIO_NUM;
  cfg.xclk_freq_hz = 20000000;
  cfg.pixel_format = PIXFORMAT_JPEG;
  cfg.frame_size   = FRAMESIZE_QVGA;  // 320x240 (4:3 exact match for floor_seg_b0.onnx)
  cfg.jpeg_quality = g_quality;
  if (psramFound()) {
    cfg.fb_count    = 2;
    cfg.fb_location = CAMERA_FB_IN_PSRAM;
    cfg.grab_mode   = CAMERA_GRAB_LATEST;
  } else {
    cfg.fb_count    = 1;
    cfg.fb_location = CAMERA_FB_IN_DRAM;
    cfg.grab_mode   = CAMERA_GRAB_WHEN_EMPTY;
  }

  g_cameraErr = esp_camera_init(&cfg);
  g_cameraOk  = (g_cameraErr == ESP_OK);
  if (g_cameraOk) {
    sensor_t *s = esp_camera_sensor_get();
    if (s) g_sensorPid = s->id.PID;
  }

  // 2. Initialize DRV8833 on GPIO 12, 13, 14, 15 (LEDC channels 2..5)
  initMotors();

  // 3. Connect Wi-Fi (STA with Hotspot fallback) & disable Wi-Fi modem sleep
  bool hasCreds = (!FORCE_AP_MODE && strlen(WIFI_SSID) > 0 && strcmp(WIFI_SSID, "YOUR_WIFI_NAME") != 0);
  if (hasCreds) {
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    unsigned long t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < 10000) {
      delay(250);
    }
  }

  if (!FORCE_AP_MODE && WiFi.status() == WL_CONNECTED) {
    g_isApMode = false;
  } else {
    g_isApMode = true;
    WiFi.mode(WIFI_AP);
    WiFi.softAP(AP_SSID, AP_PASSWORD);
  }
  WiFi.setSleep(false);  // Critical for low-jitter MJPEG + UDP latency

  // 4. Start HTTP + MJPEG + UDP servers + mDNS (esp32-robot.local)
  startServers();
  if (MDNS.begin(MDNS_HOST)) {
    MDNS.addService("http", "tcp", 80);
  }

  String ip = g_isApMode ? WiFi.softAPIP().toString() : WiFi.localIP().toString();
  Serial.println("\n=== ESP32-CAM Robot Node Ready ===");
  Serial.printf("Mode   : %s | IP: %s (mDNS: %s.local)\n", g_isApMode ? "AP Hotspot" : "STA", ip.c_str(), MDNS_HOST);
  Serial.printf("Stream : http://%s:81/stream (QVGA)\n", ip.c_str());
  Serial.printf("Status : http://%s/status\n", ip.c_str());
  Serial.printf("UDP    : %s:%d (IN1=12 IN2=13 IN3=14 IN4=15)\n", ip.c_str(), MOTOR_UDP_PORT);
  Serial.printf("Camera : %s (err=0x%x)\n", g_cameraOk ? "OK" : "FAIL", (unsigned int)g_cameraErr);
}

static void updateHeartbeatLed() {
  unsigned long now = millis();
  unsigned long interval = g_cameraOk ? (g_ledOn ? 60UL : 1940UL) : 150UL;
  if (now - g_lastLedMs >= interval) {
    g_lastLedMs = now;
    g_ledOn = !g_ledOn;
    digitalWrite(STATUS_LED_GPIO, g_ledOn ? LOW : HIGH);
  }
}

void loop() {
  pollMotorUdp();
  updateMotorOutputs();
  checkMotorWatchdog();
  updateHeartbeatLed();
  delay(2);
}
