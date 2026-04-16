import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class PLCChannel:
    def __init__(self, num_paths=5):
        self.num_paths = num_paths
        self.gains = np.random.uniform(0.1, 1.0, num_paths)
        self.delays = np.random.uniform(0, 1e-6, num_paths)

    def get_freq_response(self, freqs):
        h_f = np.zeros(len(freqs), dtype=complex)
        for i in range(self.num_paths):
            h_f += self.gains[i] * np.exp(-1j * 2 * np.pi * freqs * self.delays[i])
        return h_f

    def apply(self, sig_freq, freqs):
        return sig_freq * self.get_freq_response(freqs)

class MiddletonNoise:
    def __init__(self, A=0.1, Gamma=0.01, sigma_sq=1.0):
        self.A = A
        self.Gamma = Gamma
        self.sigma_sq = sigma_sq
        self.max_m = 10

    def generate(self, size):
        weights = [np.exp(-self.A) * (self.A**m) / math.factorial(m) for m in range(self.max_m)]
        weights = np.array(weights) / sum(weights)
        
        vars_m = [self.sigma_sq * ((m / self.A) + self.Gamma) / (1 + self.Gamma) for m in range(self.max_m)]
        
        components = np.random.choice(self.max_m, size=size, p=weights)
        noise = np.zeros(size, dtype=complex)
        
        for m in range(self.max_m):
            mask = (components == m)
            cnt = np.sum(mask)
            if cnt > 0:
                std = np.sqrt(vars_m[m] / 2)
                noise[mask] = np.random.normal(0, std, cnt) + 1j * np.random.normal(0, std, cnt)
                
        return noise

class OFDMTransceiver:
    def __init__(self, fft_size=4096, act_sub=917, cp_len=512):
        self.fft_size = fft_size
        self.act_sub = act_sub
        self.cp_len = cp_len
        self.indices = np.arange(1, act_sub + 1)

    def modulate(self, bits, mode='QPSK'):
        if mode == 'QPSK':
            bits_r = bits.reshape(-1, 2)
            syms = 2 * bits_r[:, 0] - 1 + 1j * (2 * bits_r[:, 1] - 1)
            return syms / np.sqrt(2)
        elif mode == '16QAM':
            bits_r = bits.reshape(-1, 4)
            m = {(0,0,0,0): -3-3j, (0,0,0,1): -3-1j, (0,0,1,1): -3+1j, (0,0,1,0): -3+3j,
                 (0,1,0,0): -1-3j, (0,1,0,1): -1-1j, (0,1,1,1): -1+1j, (0,1,1,0): -1+3j,
                 (1,1,0,0):  1-3j, (1,1,0,1):  1-1j, (1,1,1,1):  1+1j, (1,1,1,0):  1+3j,
                 (1,0,0,0):  3-3j, (1,0,0,1):  3-1j, (1,0,1,1):  3+1j, (1,0,1,0):  3+3j}
            syms = np.array([m[tuple(b)] for b in bits_r])
            return syms / np.sqrt(10)

    def transmit(self, syms):
        frame_f = np.zeros(self.fft_size, dtype=complex)
        frame_f[self.indices] = syms
        
        frame_t = np.fft.ifft(frame_f)
        return np.concatenate([frame_t[-self.cp_len:], frame_t])

    def receive(self, rx_sig, h_f=None):
        frame_t = rx_sig[self.cp_len:self.cp_len + self.fft_size]
        frame_f = np.fft.fft(frame_t)
        rx_syms = frame_f[self.indices]
        
        if h_f is not None:
            rx_syms /= h_f[self.indices]
            
        return rx_syms

    def demodulate(self, syms, mode='QPSK'):
        if mode == 'QPSK':
            b = np.zeros((len(syms), 2), dtype=int)
            b[:, 0], b[:, 1] = (np.real(syms) > 0).astype(int), (np.imag(syms) > 0).astype(int)
            return b.flatten()
        elif mode == '16QAM':
            s = syms * np.sqrt(10)
            return np.stack([
                (np.real(s) > 0).astype(int),
                (np.abs(np.real(s)) < 2).astype(int),
                (np.imag(s) > 0).astype(int),
                (np.abs(np.imag(s)) < 2).astype(int)
            ], axis=1).flatten()

class InterferenceClassifier(nn.Module):
    def __init__(self, in_dim=128, n_classes=3):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 4, 5, stride=2)
        self.conv2 = nn.Conv1d(4, 8, 5, stride=2)
        self.fc = nn.Linear(8 * 29, n_classes)

    def forward(self, x):
        x = F.relu(self.conv2(F.relu(self.conv1(x))))
        return self.fc(x.view(x.size(0), -1))

class ChannelPredictor(nn.Module):
    def __init__(self, in_sz=1, hid_sz=8):
        super().__init__()
        self.lstm = nn.LSTM(in_sz, hid_sz, batch_first=True)
        self.fc = nn.Linear(hid_sz, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

class AdaptiveController(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 8)
        self.fc2 = nn.Linear(8, 2)

    def forward(self, x):
        return F.softmax(self.fc2(F.relu(self.fc1(x))), dim=1)

def run_sim():
    fft_sz, act_sub, cp = 4096, 917, 512
    fs = 50e6
    freqs = np.linspace(0, fs, fft_sz)
    
    chan = PLCChannel(5)
    noise_gen = MiddletonNoise(0.1, 0.01, 0.01)
    ofdm = OFDMTransceiver(fft_sz, act_sub, cp)
    
    clf = InterferenceClassifier()
    pred = ChannelPredictor()
    ctrl = AdaptiveController()
    
    with torch.no_grad():
        mod_idx = torch.argmax(ctrl(torch.tensor([[0.5, 0.0]]))).item()
    
    mod = '16QAM' if mod_idx == 1 else 'QPSK'
    b_per_sym = 4 if mod == '16QAM' else 2
    print(f"Modulation: {mod}")
    
    tx_bits = np.random.randint(0, 2, act_sub * b_per_sym)
    syms = ofdm.modulate(tx_bits, mod)
    
    syms_ch = syms * chan.get_freq_response(freqs[ofdm.indices])
    tx_sig = ofdm.transmit(syms_ch)
    
    rx_sig = tx_sig + noise_gen.generate(len(tx_sig))
    rx_syms = ofdm.receive(rx_sig, chan.get_freq_response(freqs))
    rx_bits = ofdm.demodulate(rx_syms, mod)
    
    ber = np.sum(tx_bits != rx_bits) / len(tx_bits)
    thr = (len(tx_bits) * (1 - ber)) / (len(rx_sig) / fs)
    
    print(f"BER: {ber:.5f} | Throughput: {thr/1e6:.2f} Mbps")
    print(f"Pred SNR: {pred(torch.tensor([[[10.], [12.], [14.]]])).item():.2f} dB")
    print(f"Interference vars: {F.softmax(clf(torch.randn(1, 1, 128).abs()), dim=1).detach().numpy()[0]}")

if __name__ == "__main__":
    run_sim()
