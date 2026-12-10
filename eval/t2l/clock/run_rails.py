import numpy as np, json
from detector import Rail, read
tp = np.linspace(0, 1, 401)
R = {
 "two tones 2 + 6 cycles":     lambda t: 0.5+0.3*np.sin(2*np.pi*2*t+.3)+0.07*np.sin(2*np.pi*6*t+1.1),
 "decay + wave (5 cycles)":    lambda t: 0.6*np.exp(-3*t)+0.08*np.sin(2*np.pi*5*t+0.4),
 "line + tone (3 cycles)":     lambda t: 0.8*t+0.1*np.sin(2*np.pi*3*t),
 "single tone (4 cycles)":     lambda t: np.sin(2*np.pi*4*t+0.2),
 "equal amplitude 2 + 20 cycles": lambda t: 0.5+0.2*np.sin(2*np.pi*2*t+0.3)+0.2*np.sin(2*np.pi*20*t+0.7),
 "logistic (no tone)":         lambda t: 1/(1+np.exp(-12*(t-0.5))),
 "two tones 4 + 5.5 (ratio 1.375)": lambda t: np.sin(2*np.pi*4*t)+0.8*np.sin(2*np.pi*5.5*t+0.5),
 "two close tones 4 + 4.6":    lambda t: np.sin(2*np.pi*4*t)+0.8*np.sin(2*np.pi*4.6*t+0.5),
}
if __name__ != "__main__": R = R
if __name__ == "__main__":
    out = {}
    for name, fn in R.items():
        print("==", name); out[name] = read(Rail(tp, fn(tp)))
    json.dump(out, open("rails.json", "w"), indent=1, default=float)
