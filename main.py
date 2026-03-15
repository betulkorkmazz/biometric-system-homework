import numpy as np
import matplotlib.pyplot as plt

# 1) Veri yükleme
data = np.load("Features.npz")
Features = data["Features"]

# 2) İlk 100 kişiyi al
Features = Features[:, :100, :]

# 3) Normalize et (0-1 arası)
min_val = Features.min()
max_val = Features.max()
Features = (Features - min_val) / (max_val - min_val)

# 4) Euclidean distance
def euclidean_distance(a, b):
    return np.linalg.norm(a - b)

# 5) Score fonksiyonu
def score(a, b):
    d = euclidean_distance(a, b)
    return 1 / (1 + d)

# 6) Genuine score hesaplama (aynı kişi)
genuine_scores = []

for person in range(100):
    for i in range(10):
        for j in range(i+1, 10):
            v1 = Features[i, person]
            v2 = Features[j, person]
            genuine_scores.append(score(v1, v2))

genuine_scores = np.array(genuine_scores)

# 7) Imposter score hesaplama (farklı kişiler)
imposter_scores = []

for t in range(10):
    for p1 in range(100):
        for p2 in range(p1+1, 100):
            v1 = Features[t, p1]
            v2 = Features[t, p2]
            imposter_scores.append(score(v1, v2))

imposter_scores = np.array(imposter_scores)

# 8) Genuine ve Imposter dağılımı grafiği
plt.figure(figsize=(8,5))
plt.hist(genuine_scores, bins=50, alpha=0.5, label="Genuine Scores")
plt.hist(imposter_scores, bins=50, alpha=0.5, label="Imposter Scores")
plt.legend()
plt.title("Genuine vs Imposter Score Distribution")
plt.xlabel("Score")
plt.ylabel("Frequency")
plt.show()

# 9) Threshold değerleri
thresholds = np.linspace(0,1,200)

FAR = []
FRR = []

# 10) FAR ve FRR hesaplama
for t in thresholds:

    far = np.sum(imposter_scores >= t) / len(imposter_scores)
    frr = np.sum(genuine_scores < t) / len(genuine_scores)

    FAR.append(far)
    FRR.append(frr)

FAR = np.array(FAR)
FRR = np.array(FRR)

# 11) EER hesaplama
diff = np.abs(FAR - FRR)
eer_index = np.argmin(diff)

EER = FAR[eer_index]
eer_threshold = thresholds[eer_index]

print("EER:", EER)
print("EER Threshold:", eer_threshold)

# 12) FAR - FRR grafiği (threshold'a göre)
plt.figure(figsize=(8,5))
plt.plot(thresholds, FAR, label="FAR")
plt.plot(thresholds, FRR, label="FRR")

plt.scatter(eer_threshold, EER, label="EER")

plt.title("FAR and FRR vs Threshold")
plt.xlabel("Threshold")
plt.ylabel("Error Rate")
plt.legend()
plt.show()

# 13) FAR vs FRR grafiği (ROC benzeri)
plt.figure(figsize=(6,6))
plt.plot(FAR, FRR)

plt.title("FAR vs FRR")
plt.xlabel("FAR")
plt.ylabel("FRR")
plt.show()