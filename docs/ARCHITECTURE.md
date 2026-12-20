# Arquitectura Técnica de PRISM

## 1. Flujo de inferencia y refracción espectral

Dado un estado latente de entrada $s_{in} \in \mathbb{R}^d$:

1. **Nivel 0 (Holón raíz / sentido común):** calcula la predicción macro $s_{curr} = \text{forward}(s_{in})$ sobre la banda troncal (`macro_slice`).
2. **Criterio de parada (*early-exit*):** mide la energía residual $E = \| s_{true} - s_{curr} \|^2$. Si $E \le \tau_{stop}$, devuelve $s_{curr}$ en 1 salto local (`0 ms` de red).
3. **Prisma de proyección (`SpectralPrism`):** si $E > \tau_{stop}$, divide el residuo en $M$ bandas semánticas ortogonales y dispara en paralelo **únicamente** las ramas con energía de banda $> \tau_{refract}$.
4. **Ruteo P2P (DHT LSH + BGP semántico):** cada banda se consulta mediante `SimHashLSH` (distancia de Hamming) y se selecciona el par con mayor puntaje $\cos(b_{vec}, c_{child}) \cdot \text{reputation}_{child}$.
5. **Refracción recursiva (Nivel 2):** si tras recibir la respuesta del especialista sigue existiendo sorpresa residual en su banda, refracta a los sub-holones correspondientes y converge al nodo origen.

---

## 2. Solución a los problemas duros

### A. Deriva de representación ("TCP/IP Semántico")
- **Problema:** Si cada nodo actualiza sus pesos de forma independiente, su espacio latente rota y los vecinos dejan de interpretar los vectores recibidos.
- **Solución implementada en `FractalHolon`:**
  - Existe un codebook compartido de anclajes ortogonales (`anchor_basis`, $K \times d$).
  - El núcleo predictor (`W_enc`, `W_dec`) aprende rápido (`lr = 0.12`), mientras que el puerto externo (`W_port`) se actualiza a velocidad ultra-lenta (`lr_port = 0.004`) y está regularizado tanto hacia la identidad como mediante la pérdida de preservación relativa:
    $$\mathcal{L}_{anchor} = \| A (s_{out} - s_{raw}) \|^2$$
  - En la simulación, al desactivar el anclaje e introducir deriva rotacional ortogonal (transformada de Cayley), la red pierde el *early-exit* (`0%`) y dispara más del cuádruple de nodos.

### B. Entrenamiento sin Backpropagation global
- **Problema:** No es viable propagar gradientes de extremo a extremo sobre una red P2P asíncrona.
- **Solución implementada:**
  - **Actualización estrictamente local:** cada holón actualiza sus pesos usando solo el par local $(s_{in}, s_{target})$ observado en su banda, sin pedir gradientes a hijos ni padres.
  - **Regularización VICReg local:** cada holón mantiene un buffer deslizante de las últimas $B=32$ salidas para penalizar varianza baja ($\text{std} < \gamma$) y covarianza fuera de la diagonal, previniendo colapso representacional.
  - **Aprendizaje de router por energía ($\Delta E$):** el padre mueve el centroide de un vecino hacia la consulta solo cuando $\Delta E = E_{antes} - E_{después} > 0$.

### C. Latencia de red vs. profundidad fractal
- **Problema:** Varios saltos WAN en cascada introducen cientos de milisegundos.
- **Solución implementada en `PhysicalNetwork`:**
  - Cada enlace `(máquina_origen, holón_remoto)` integra la utilidad co-activada (`0.96 * prev + ΔE`).
  - Al superar `migrate_threshold`, el holón se replica localmente en la máquina origen (modelo *torrent seeder*), bajando el RTT de ~140–340 ms a pocos milisegundos.

### D. Tolerancia a nodos bizantinos / ruidosos
- **Problema:** En espacio continuo no basta un hash tipo BitTorrent para validar un paquete.
- **Solución implementada:** cada banda mantiene múltiples pares en el enjambre (`H1_band{b}_p0`, `_p1`). El padre acepta la respuesta de un hijo **solo si reduce energía** ($\Delta E > 0$); si inyecta ruido, la descarta y decae su reputación BGP (`0.78 * rep`), redirigiendo el tráfico futuro al par honesto.
