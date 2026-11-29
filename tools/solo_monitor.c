/*
 * solo_monitor: stream live 8 kHz s16le mono PCM from an ESP32-S3 Solo modem (:8302)
 * straight to the Mac's default speaker via macOS AudioToolbox (zero external deps).
 *
 * Build:
 *   clang -O2 -Wall -Wextra tools/solo_monitor.c -framework AudioToolbox -o tools/solo_monitor
 *
 * Usage:
 *   ./solo_monitor <board-ip> [port] [--gain 0.5]
 *   ./solo_monitor 192.168.142.1
 */
#include <AudioToolbox/AudioToolbox.h>
#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <pthread.h>
#include <signal.h>
#include <sys/time.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define SAMPLE_RATE 8000
#define RECV_TIMEOUT_S 1
#define QUIET_LIMIT_S 5
#define BUF_SAMPLES 160 /* 20 ms per AudioQueue buffer */
#define BUF_BYTES (BUF_SAMPLES * sizeof(int16_t))
#define NUM_BUFFERS 4
#define RING_SAMPLES 8192 /* ~1 s jitter ring */

typedef struct {
    int16_t data[RING_SAMPLES];
    uint32_t head;
    uint32_t tail;
    pthread_mutex_t mu;
    float gain;
    volatile sig_atomic_t stop;
} MonitorState;

static MonitorState g_state;

/* Ctrl-C stops the loop; a second Ctrl-C exits at once (the loop may be waiting on a stream that ended without a
 * close, as after the board reboots: the connection then looks open on the Mac and recv() never returns). */
static void handle_sig(int sig) {
    (void)sig;
    if (g_state.stop) _exit(130);
    g_state.stop = 1;
}

static void aq_callback(void *user_data, AudioQueueRef aq, AudioQueueBufferRef buf) {
    MonitorState *st = (MonitorState *)user_data;
    int16_t *out = (int16_t *)buf->mAudioData;

    pthread_mutex_lock(&st->mu);
    uint32_t avail = st->head - st->tail;
    uint32_t take = avail < BUF_SAMPLES ? avail : BUF_SAMPLES;
    for (uint32_t i = 0; i < take; ++i) {
        float s = (float)st->data[(st->tail + i) & (RING_SAMPLES - 1)] * st->gain;
        if (s > 32767.0f) s = 32767.0f;
        if (s < -32768.0f) s = -32768.0f;
        out[i] = (int16_t)s;
    }
    st->tail += take;
    pthread_mutex_unlock(&st->mu);

    if (take < BUF_SAMPLES) {
        memset(out + take, 0, (BUF_SAMPLES - take) * sizeof(int16_t));
    }
    buf->mAudioDataByteSize = BUF_BYTES;
    if (!st->stop) {
        AudioQueueEnqueueBuffer(aq, buf, 0, NULL);
    }
}

static int connect_tcp(const char *host, const char *port) {
    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo *res = NULL;
    int err = getaddrinfo(host, port, &hints, &res);
    if (err != 0) {
        fprintf(stderr, "solo_monitor: resolve %s:%s failed: %s\n", host, port, gai_strerror(err));
        return -1;
    }
    int fd = -1;
    for (struct addrinfo *p = res; p != NULL; p = p->ai_next) {
        fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        if (connect(fd, p->ai_addr, p->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) {
        fprintf(stderr, "solo_monitor: connect %s:%s failed: %s\n", host, port, strerror(errno));
    }
    return fd;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <board-ip> [port] [--gain 0.5]\n", argv[0]);
        return 1;
    }
    const char *host = argv[1];
    const char *port = "8302";
    g_state.gain = 0.5f; /* gentle default volume for continuous HF tones */

    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--gain") == 0 && i + 1 < argc) {
            g_state.gain = (float)atof(argv[++i]);
        } else if (argv[i][0] != '-') {
            port = argv[i];
        }
    }

    /* sigaction without SA_RESTART: macOS's signal() restarts recv() after the handler, so a blocked recv() never saw
     * the stop flag and Ctrl-C did nothing */
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = handle_sig;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    pthread_mutex_init(&g_state.mu, NULL);

    int fd = connect_tcp(host, port);
    if (fd < 0) return 1;
    /* recv() gives up after RECV_TIMEOUT_S so the loop sees Ctrl-C and notices a stream that went quiet */
    struct timeval tv = {RECV_TIMEOUT_S, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    fprintf(stderr, "solo_monitor: connected to %s:%s (8 kHz s16le mono, gain=%.2f) — Ctrl-C to stop\n",
            host, port, g_state.gain);

    AudioStreamBasicDescription fmt;
    memset(&fmt, 0, sizeof(fmt));
    fmt.mSampleRate = SAMPLE_RATE;
    fmt.mFormatID = kAudioFormatLinearPCM;
    fmt.mFormatFlags = kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked;
    fmt.mBitsPerChannel = 16;
    fmt.mChannelsPerFrame = 1;
    fmt.mBytesPerFrame = 2;
    fmt.mFramesPerPacket = 1;
    fmt.mBytesPerPacket = 2;

    AudioQueueRef aq = NULL;
    OSStatus st = AudioQueueNewOutput(&fmt, aq_callback, &g_state, NULL, NULL, 0, &aq);
    if (st != noErr) {
        fprintf(stderr, "solo_monitor: AudioQueueNewOutput failed (%d)\n", (int)st);
        close(fd);
        return 1;
    }
    AudioQueueBufferRef bufs[NUM_BUFFERS];
    for (int i = 0; i < NUM_BUFFERS; ++i) {
        AudioQueueAllocateBuffer(aq, BUF_BYTES, &bufs[i]);
        memset(bufs[i]->mAudioData, 0, BUF_BYTES);
        bufs[i]->mAudioDataByteSize = BUF_BYTES;
        AudioQueueEnqueueBuffer(aq, bufs[i], 0, NULL);
    }
    AudioQueueStart(aq, NULL);

    uint8_t raw[BUF_BYTES];
    size_t carry = 0;
    int quiet_s = 0;
    while (!g_state.stop) {
        ssize_t n = recv(fd, raw + carry, sizeof(raw) - carry, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                if (++quiet_s == QUIET_LIMIT_S) fprintf(stderr, "solo_monitor: no audio for %d s (board rebooted?)\n", QUIET_LIMIT_S);
                continue;
            }
            fprintf(stderr, "solo_monitor: stream closed\n");
            break;
        }
        quiet_s = 0;
        size_t total = carry + (size_t)n;
        size_t n_samps = total / 2;
        carry = total & 1;

        pthread_mutex_lock(&g_state.mu);
        for (size_t i = 0; i < n_samps; ++i) {
            int16_t s = (int16_t)((uint16_t)raw[2 * i] | ((uint16_t)raw[2 * i + 1] << 8));
            if (g_state.head - g_state.tail >= RING_SAMPLES) {
                g_state.tail++; /* keep live latency bounded */
            }
            g_state.data[g_state.head++ & (RING_SAMPLES - 1)] = s;
        }
        pthread_mutex_unlock(&g_state.mu);

        if (carry) raw[0] = raw[total - 1];
    }

    g_state.stop = 1;
    AudioQueueStop(aq, true);
    AudioQueueDispose(aq, true);
    close(fd);
    pthread_mutex_destroy(&g_state.mu);
    return 0;
}
