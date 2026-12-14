# Validação da ficha `volvo_ec200d`

Gerado por `ferramentas/valida_ficha.py`. Modelo MuJoCo gerado da ficha × dados publicados.

| Grandeza | Publicado | Modelo | Erro |
|---|---|---|---|
| massa operacional [kg] | 1.976e+04 | 1.976e+04 | +0.0% |
| alcance max [m] | 9.88 | 9.877 | -0.0% |
| profundidade max [m] | 6.72 | 6.685 | -0.5% |
| altura corte max [m] | 9.41 | 9.397 | -0.1% |
| alcance max solo [m] | 9.74 | 9.742 | +0.0% |
| altura descarga max [m] | 6.53 | 6.518 | -0.2% |
| raio giro frontal min [m] | 3.65 | 3.599 | -1.4% |
| rotacao cacamba [°] | 175 | 174.8 | -0.1% |
| comprimento total (transporte) [m] | 9.56 | 9.484 | -0.8% |
| altura lanca (transporte) [m] | 2.92 | 2.929 | +0.3% |
| força ISO 6015 cacamba [kN] | 126 | 126 | +0.0% |
| força ISO 6015 braco [kN] | 92 | 94.56 | +2.8% |

Inércia de giro na pose de referência (sem publicação para comparar): 9.36e+04 kg·m² (o hydrasim usa 1,5·10⁵ kg·m² para a classe PC200).

## Tabela de elevação (ISO 10567), kg na ponta do braço sem caçamba

| Altura | Raio | Lado | Tabela | Modelo | Erro | Limite tabela / modelo |
|---|---|---|---|---|---|---|
| +7.5 m | 6.0 m | longitudinal | 4180 | 4136 | -1% | hidr. / hidr. |
| +7.5 m | 6.0 m | transversal | 4180 | 4136 | -1% | hidr. / hidr. |
| +6.0 m | 6.0 m | longitudinal | 4070 | 4215 | +4% | hidr. / hidr. |
| +6.0 m | 6.0 m | transversal | 4070 | 4215 | +4% | hidr. / hidr. |
| +4.5 m | 6.0 m | longitudinal | 4520 | 4652 | +3% | hidr. / hidr. |
| +4.5 m | 6.0 m | transversal | 4470 | 4300 | -4% | tomb. / tomb. |
| +4.5 m | 7.5 m | longitudinal | 4270 | 4443 | +4% | hidr. / hidr. |
| +4.5 m | 7.5 m | transversal | 3120 | 3036 | -3% | tomb. / tomb. |
| +3.0 m | 4.5 m | longitudinal | 6730 | 6820 | +1% | hidr. / hidr. |
| +3.0 m | 4.5 m | transversal | 6450 | 6230 | -3% | tomb. / tomb. |
| +3.0 m | 6.0 m | longitudinal | 5250 | 5397 | +3% | hidr. / hidr. |
| +3.0 m | 6.0 m | transversal | 4240 | 4121 | -3% | tomb. / tomb. |
| +3.0 m | 7.5 m | longitudinal | 4580 | 4707 | +3% | hidr. / tomb. |
| +3.0 m | 7.5 m | transversal | 3030 | 2965 | -2% | tomb. / tomb. |
| +1.5 m | 4.5 m | longitudinal | 8270 | 8404 | +2% | hidr. / hidr. |
| +1.5 m | 4.5 m | transversal | 5970 | 5849 | -2% | tomb. / tomb. |
| +1.5 m | 6.0 m | longitudinal | 6030 | 6194 | +3% | hidr. / hidr. |
| +1.5 m | 6.0 m | transversal | 4010 | 3942 | -2% | tomb. / tomb. |
| +1.5 m | 7.5 m | longitudinal | 4460 | 4615 | +3% | tomb. / tomb. |
| +1.5 m | 7.5 m | transversal | 2910 | 2882 | -1% | tomb. / tomb. |
| +0.0 m | 4.5 m | longitudinal | 9140 | 9325 | +2% | hidr. / hidr. |
| +0.0 m | 4.5 m | transversal | 5700 | 5646 | -1% | tomb. / tomb. |
| +0.0 m | 6.0 m | longitudinal | 6030 | 6282 | +4% | tomb. / tomb. |
| +0.0 m | 6.0 m | transversal | 3840 | 3818 | -1% | tomb. / tomb. |
| +0.0 m | 7.5 m | longitudinal | 4370 | 4550 | +4% | tomb. / tomb. |
| +0.0 m | 7.5 m | transversal | 2830 | 2822 | -0% | tomb. / tomb. |
| -1.5 m | 3.0 m | longitudinal | 8680 | 9004 | +4% | hidr. / hidr. |
| -1.5 m | 3.0 m | transversal | 8680 | 9004 | +4% | hidr. / hidr. |
| -1.5 m | 4.5 m | longitudinal | 9280 | 9500 | +2% | hidr. / hidr. |
| -1.5 m | 6.0 m | longitudinal | 5950 | 6232 | +5% | tomb. / tomb. |
| -1.5 m | 6.0 m | transversal | 3770 | 3774 | +0% | tomb. / tomb. |
| -1.5 m | 7.5 m | longitudinal | 4330 | 4540 | +5% | tomb. / tomb. |
| -1.5 m | 7.5 m | transversal | 2800 | 2813 | +0% | tomb. / tomb. |
| -3.0 m | 1.5 m | longitudinal | 9580 | 9608 | +0% | hidr. / hidr. |
| -3.0 m | 1.5 m | transversal | 9580 | 9608 | +0% | hidr. / hidr. |
| -3.0 m | 3.0 m | longitudinal | 12570 | 12818 | +2% | hidr. / hidr. |
| -3.0 m | 3.0 m | transversal | 10850 | 10610 | -2% | tomb. / tomb. |
| -3.0 m | 4.5 m | longitudinal | 8750 | 8983 | +3% | hidr. / hidr. |
| -3.0 m | 4.5 m | transversal | 5680 | 5672 | -0% | tomb. / tomb. |
| -3.0 m | 6.0 m | longitudinal | 5980 | 6280 | +5% | tomb. / tomb. |
| -3.0 m | 6.0 m | transversal | 3790 | 3817 | +1% | tomb. / tomb. |
| -4.5 m | 3.0 m | longitudinal | 10230 | 10507 | +3% | hidr. / hidr. |
| -4.5 m | 3.0 m | transversal | 10230 | 10507 | +3% | hidr. / hidr. |
| -4.5 m | 4.5 m | longitudinal | 7260 | 7485 | +3% | hidr. / hidr. |
| -4.5 m | 4.5 m | transversal | 5870 | 5861 | -0% | tomb. / tomb. |
| -4.5 m | 5.6 m | longitudinal | 5490 | 5694 | +4% | hidr. / hidr. |
| -4.5 m | 5.6 m | transversal | 4320 | 4365 | +1% | tomb. / tomb. |

- valores limitados por **tombamento** na tabela: erro médio +0.2%, erro absoluto mediano 2.1% (24 pontos)
- valores limitados por **hidráulica** na tabela: erro médio +2.3%, erro absoluto mediano 2.7% (23 pontos)
- pontos da tabela **fora do alcance** do modelo (ponta do braço): -3.0 m / 7.0 m, -1.5 m / 1.5 m, -1.5 m / 7.8 m, +0.0 m / 3.0 m, +0.0 m / 8.3 m, +1.5 m / 8.5 m, +3.0 m / 8.4 m, +4.5 m / 8.0 m, +6.0 m / 7.3 m, +7.5 m / 6.1 m. Nas colunas de alcance máximo o prospecto dá 0,1–0,2 m a mais do que a geometria que reproduz as faixas de trabalho; os pontos junto da máquina pedem o braço mais recolhido do que a faixa ajustada. Os dois casos mostram o que o prospecto não determina.
