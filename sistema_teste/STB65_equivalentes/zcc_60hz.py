#!/usr/bin/env python3
"""STB-65: impedancias de curto-circuito (Thevenin) de cada barra em 60 Hz.

    python3 zcc_60hz.py stb65_Yn_60Hz.mat [--sbase 100] [--out stb65_Zcc_60Hz]

Zn = inv(Yn) e a matriz de impedancia nodal trifasica (195 x 195). O bloco 3 x 3 da diagonal
de cada barra, levado a componentes simetricas (Fortescue), da as impedancias de Thevenin
vistas da barra:  Z0 (sequencia zero), Z1 (positiva) e Z2 (negativa).

Com tensao pre-falta igual a nominal (1 pu):
    Scc3f = kV^2 / |Z1|                  [MVA]   curto trifasico
    Icc3f = kV / (sqrt(3) |Z1|)          [kA]
    Icc1f = sqrt(3) kV / |Z0 + Z1 + Z2|  [kA]    curto fase-terra franco

Saidas: <out>.csv (uma linha por barra) e <out>.mat (as mesmas grandezas, complexas).
Requer numpy e scipy.
"""
import argparse
import csv
import warnings

import numpy as np
from scipy.io import loadmat, savemat

a_ = np.exp(2j * np.pi / 3)
A = np.array([[1, 1, 1], [1, a_ * a_, a_], [1, a_, a_ * a_]])      # Vabc = A V012
AI = np.linalg.inv(A)


def sequence_blocks(Yn):
    """Thevenin 3x3 sequence impedance block of every bus: Zs[n, 3, 3] (ordem 0, 1, 2)."""
    n = Yn.shape[0] // 3
    Zn = np.linalg.inv(Yn)
    return np.array([AI @ Zn[3 * i:3 * i + 3, 3 * i:3 * i + 3] @ A for i in range(n)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('mat'); ap.add_argument('--sbase', type=float, default=100.0, help='potencia base, MVA (padrao 100)')
    ap.add_argument('--out', default='stb65_Zcc_60Hz')
    a = ap.parse_args()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = loadmat(a.mat)
    Yn = np.asarray(m['Yn']); no = m['barra_no'].ravel().astype(int); kv = m['barra_kV'].ravel()
    nome = [str(x[0][0]) for x in m['barra_nome']]
    Zs = sequence_blocks(Yn)
    Z0, Z1, Z2 = Zs[:, 0, 0], Zs[:, 1, 1], Zs[:, 2, 2]
    off = Zs.copy(); off[:, [0, 1, 2], [0, 1, 2]] = 0
    acopl = np.abs(off).max(axis=(1, 2)) / np.abs(Z1)              # termos entre sequencias, relativos a |Z1|
    zb = kv ** 2 / a.sbase
    scc = kv ** 2 / np.abs(Z1); i3 = kv / (np.sqrt(3) * np.abs(Z1)); i1 = np.sqrt(3) * kv / np.abs(Z0 + Z1 + Z2)
    cols = ['barra', 'nome', 'kV', 'R1_ohm', 'X1_ohm', 'R0_ohm', 'X0_ohm', 'R2_ohm', 'X2_ohm',
            'R1_pu', 'X1_pu', 'R0_pu', 'X0_pu', 'X1_sobre_R1', 'Z0_sobre_Z1', 'Scc3f_MVA', 'Icc3f_kA', 'Icc1f_kA']
    with open(a.out + '.csv', 'w', newline='', encoding='utf-8') as fh:
        wr = csv.writer(fh); wr.writerow(cols)
        for k in range(no.size):
            wr.writerow([no[k], nome[k], '%g' % kv[k]] + ['%.6g' % v for v in (
                Z1[k].real, Z1[k].imag, Z0[k].real, Z0[k].imag, Z2[k].real, Z2[k].imag,
                Z1[k].real / zb[k], Z1[k].imag / zb[k], Z0[k].real / zb[k], Z0[k].imag / zb[k],
                Z1[k].imag / Z1[k].real, abs(Z0[k]) / abs(Z1[k]), scc[k], i3[k], i1[k])])
    col = lambda v: np.asarray(v).reshape(-1, 1)
    savemat(a.out + '.mat', dict(
        barra_no=col(no.astype(float)), barra_nome=np.array(nome, dtype=object).reshape(-1, 1), barra_kV=col(kv),
        Z0=col(Z0), Z1=col(Z1), Z2=col(Z2), Z012=Zs, Zbase=col(zb), Sbase_MVA=a.sbase,
        Z0_pu=col(Z0 / zb), Z1_pu=col(Z1 / zb), Z2_pu=col(Z2 / zb),
        Scc3f_MVA=col(scc), Icc3f_kA=col(i3), Icc1f_kA=col(i1), acoplamento_seq=col(acopl),
        info=('STB-65, 60 Hz: impedancias de Thevenin de cada barra [ohm] em sequencia zero (Z0), positiva (Z1) e negativa (Z2), '
              'obtidas do bloco diagonal de inv(Yn) com Fortescue. Z012(k,:,:) e o bloco 3x3 completo da barra k. '
              '_pu na base Sbase_MVA e barra_kV. Scc3f = kV^2/|Z1|, Icc3f = kV/(sqrt(3)|Z1|), Icc1f = sqrt(3) kV/|Z0+Z1+Z2|, '
              'com tensao pre-falta nominal. acoplamento_seq: maior termo entre sequencias do bloco dividido por |Z1|.')),
            do_compression=True, oned_as='column')
    print('%d barras; base %g MVA; escritos %s.csv e %s.mat' % (no.size, a.sbase, a.out, a.out))
    print('maior termo entre sequencias / |Z1|: mediana %.2e, maximo %.2e (barra %d)' % (np.median(acopl), acopl.max(), no[acopl.argmax()]))
    for v in sorted(set(kv), reverse=True):
        s = kv == v
        print('  %6g kV: %2d barras   |Z1| %8.4g a %8.4g ohm   Scc3f %7.0f a %7.0f MVA   |Z0|/|Z1| %5.2f a %5.2f'
              % (v, s.sum(), np.abs(Z1[s]).min(), np.abs(Z1[s]).max(), scc[s].min(), scc[s].max(),
                 (np.abs(Z0[s]) / np.abs(Z1[s])).min(), (np.abs(Z0[s]) / np.abs(Z1[s])).max()))


if __name__ == '__main__':
    main()
