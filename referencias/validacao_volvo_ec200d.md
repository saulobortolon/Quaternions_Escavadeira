# Validação da ficha `volvo_ec200d`

Gerado por `ferramentas/valida_ficha.py`. Modelo MuJoCo gerado da ficha × dados publicados.

| Grandeza | Publicado | Modelo | Erro |
|---|---|---|---|
| massa operacional [kg] | 1.976e+04 | 1.976e+04 | +0.0% |
| alcance max [m] | 9.88 | 9.812 | -0.7% |
| profundidade max [m] | 6.72 | 6.661 | -0.9% |
| altura corte max [m] | 9.41 | 9.266 | -1.5% |
| alcance max solo [m] | 9.74 | 9.659 | -0.8% |
| altura descarga max [m] | 6.53 | 6.604 | +1.1% |
| raio giro frontal min [m] | 3.65 | 3.603 | -1.3% |
| rotacao cacamba [°] | 175 | 174.8 | -0.1% |
| comprimento total (transporte) [m] | 9.56 | 9.534 | -0.3% |
| altura lanca (transporte) [m] | 2.92 | 2.979 | +2.0% |
| força ISO 6015 cacamba [kN] | 126 | 124.6 | -1.1% |
| força ISO 6015 braco [kN] | 92 | 89.82 | -2.4% |

Inércia de giro na pose de referência (sem publicação para comparar): 9.59e+04 kg·m² (o hydrasim usa 1,5·10⁵ kg·m² para a classe PC200).

## Tabela de elevação (ISO 10567), kg na ponta do braço sem caçamba

| Altura | Raio | Lado | Tabela | Modelo | Erro | Limite tabela / modelo |
|---|---|---|---|---|---|---|
| +7.5 m | 6.0 m | longitudinal | 4180 | 4088 | -2% | hidr. / hidr. |
| +7.5 m | 6.0 m | transversal | 4180 | 4088 | -2% | hidr. / hidr. |
| +6.0 m | 6.0 m | longitudinal | 4070 | 4904 | +21% | hidr. / hidr. |
| +6.0 m | 6.0 m | transversal | 4070 | 4507 | +11% | hidr. / tomb. |
| +4.5 m | 6.0 m | longitudinal | 4520 | 5272 | +17% | hidr. / hidr. |
| +4.5 m | 6.0 m | transversal | 4470 | 4369 | -2% | tomb. / tomb. |
| +4.5 m | 7.5 m | longitudinal | 4270 | 4835 | +13% | hidr. / hidr. |
| +4.5 m | 7.5 m | transversal | 3120 | 3082 | -1% | tomb. / tomb. |
| +3.0 m | 4.5 m | longitudinal | 6730 | 7487 | +11% | hidr. / hidr. |
| +3.0 m | 4.5 m | transversal | 6450 | 6254 | -3% | tomb. / tomb. |
| +3.0 m | 6.0 m | longitudinal | 5250 | 5875 | +12% | hidr. / hidr. |
| +3.0 m | 6.0 m | transversal | 4240 | 4156 | -2% | tomb. / tomb. |
| +3.0 m | 7.5 m | longitudinal | 4580 | 4742 | +4% | hidr. / tomb. |
| +3.0 m | 7.5 m | transversal | 3030 | 2997 | -1% | tomb. / tomb. |
| +1.5 m | 4.5 m | longitudinal | 8270 | 8690 | +5% | hidr. / hidr. |
| +1.5 m | 4.5 m | transversal | 5970 | 5810 | -3% | tomb. / tomb. |
| +1.5 m | 6.0 m | longitudinal | 6030 | 6423 | +7% | hidr. / tomb. |
| +1.5 m | 6.0 m | transversal | 4010 | 3943 | -2% | tomb. / tomb. |
| +1.5 m | 7.5 m | longitudinal | 4460 | 4631 | +4% | tomb. / tomb. |
| +1.5 m | 7.5 m | transversal | 2910 | 2896 | -0% | tomb. / tomb. |
| +0.0 m | 4.5 m | longitudinal | 9140 | 9225 | +1% | hidr. / hidr. |
| +0.0 m | 4.5 m | transversal | 5700 | 5563 | -2% | tomb. / tomb. |
| +0.0 m | 6.0 m | longitudinal | 6030 | 6253 | +4% | tomb. / tomb. |
| +0.0 m | 6.0 m | transversal | 3840 | 3793 | -1% | tomb. / tomb. |
| +0.0 m | 7.5 m | longitudinal | 4370 | 4550 | +4% | tomb. / tomb. |
| +0.0 m | 7.5 m | transversal | 2830 | 2822 | -0% | tomb. / tomb. |
| -1.5 m | 3.0 m | longitudinal | 8680 | 9054 | +4% | hidr. / hidr. |
| -1.5 m | 3.0 m | transversal | 8680 | 9054 | +4% | hidr. / hidr. |
| -1.5 m | 4.5 m | longitudinal | 9280 | 9028 | -3% | hidr. / hidr. |
| -1.5 m | 6.0 m | longitudinal | 5950 | 6185 | +4% | tomb. / tomb. |
| -1.5 m | 6.0 m | transversal | 3770 | 3733 | -1% | tomb. / tomb. |
| -1.5 m | 7.5 m | longitudinal | 4330 | 4535 | +5% | tomb. / tomb. |
| -1.5 m | 7.5 m | transversal | 2800 | 2808 | +0% | tomb. / tomb. |
| -3.0 m | 1.5 m | longitudinal | 9580 | 9459 | -1% | hidr. / hidr. |
| -3.0 m | 1.5 m | transversal | 9580 | 9459 | -1% | hidr. / hidr. |
| -3.0 m | 3.0 m | longitudinal | 12570 | 11004 | -12% | hidr. / hidr. |
| -3.0 m | 3.0 m | transversal | 10850 | 10327 | -5% | tomb. / tomb. |
| -3.0 m | 4.5 m | longitudinal | 8750 | 8096 | -7% | hidr. / hidr. |
| -3.0 m | 4.5 m | transversal | 5680 | 5559 | -2% | tomb. / tomb. |
| -3.0 m | 6.0 m | longitudinal | 5980 | 6035 | +1% | tomb. / hidr. |
| -3.0 m | 6.0 m | transversal | 3790 | 3774 | -0% | tomb. / tomb. |
| -4.5 m | 3.0 m | longitudinal | 10230 | 8040 | -21% | hidr. / hidr. |
| -4.5 m | 3.0 m | transversal | 10230 | 8040 | -21% | hidr. / hidr. |
| -4.5 m | 4.5 m | longitudinal | 7260 | 6010 | -17% | hidr. / hidr. |
| -4.5 m | 4.5 m | transversal | 5870 | 5768 | -2% | tomb. / tomb. |

- valores limitados por **tombamento** na tabela: erro médio -0.3%, erro absoluto mediano 2.0% (23 pontos)
- valores limitados por **hidráulica** na tabela: erro médio +0.9%, erro absoluto mediano 7.0% (22 pontos)
- pontos da tabela **fora do alcance** do modelo (ponta do braço): -4.5 m / 5.6 m, -3.0 m / 7.0 m, -1.5 m / 1.5 m, -1.5 m / 7.8 m, +0.0 m / 3.0 m, +0.0 m / 8.3 m, +1.5 m / 8.5 m, +3.0 m / 8.4 m, +4.5 m / 8.0 m, +6.0 m / 7.3 m, +7.5 m / 6.1 m. Nas colunas de alcance máximo o prospecto dá 0,1–0,2 m a mais do que a geometria que reproduz as faixas de trabalho; os pontos junto da máquina pedem o braço mais recolhido do que a faixa ajustada. Os dois casos mostram o que o prospecto não determina.
