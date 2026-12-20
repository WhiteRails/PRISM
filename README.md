# PRISM — Fractal JEPA P2P

**PRISM** es un prototipo de arquitectura de IA descentralizada que combina:

1. **Holones JEPA fractales:** cada unidad es un mini-JEPA autocontenido con predictor residual local, buffer anti-colapso (VICReg) y sub-holones especializados.
2. **Luz refractada (cómputo condicional por energía):** un prisma espectral (`SpectralPrism`) descompone la sorpresa residual en bandas ortogonales y refracta en profundidad *solo* las ramas donde persiste incertidumbre.
3. **BGP Semántico + DHT LSH:** las consultas se enrutan por firma SimHash (`SemanticDHT`) y tablas locales de centroides con reputación por reducción de energía (`ΔE`), aislando pares bizantinos.
4. **Protocolo anclado ("TCP/IP Semántico"):** separa un núcleo interno plástico de un puerto de red lento y anclado a un codebook compartido, evitando que la deriva representacional rompa la comunicación entre nodos.
5. **Topología Hebbiana:** replica localmente los holones co-activados con alta frecuencia, reduciendo la latencia física (RTT) sin perder la jerarquía lógica.

---

## Estructura del proyecto

```text
PRISM/
├── prism/
│   ├── __init__.py
│   ├── math_utils.py   # Normalización, coseno y SimHash LSH
│   ├── network.py      # SemanticDHT y PhysicalNetwork (RTT + migración Hebbiana)
│   ├── holon.py        # SpectralPrism y FractalHolon (JEPA local + VICReg + Anchor + BGP)
│   └── engine.py       # FractalJEPANetwork y generador sintético multi-escala
├── examples/
│   └── run_simulation.py
├── tests/
│   └── test_prism.py
├── docs/
│   └── ARCHITECTURE.md
└── pyproject.toml
```

## Cómo ejecutar

Requisitos: Python >= 3.10 y `numpy` (y `pytest` para los tests).

```bash
# Ejecutar la simulación comparativa (anclado vs deriva vs sin Hebbian vs bizantino)
python3 examples/run_simulation.py

# Ejecutar suite de pruebas
pytest
```

Ver el diseño detallado de los problemas duros y su implementación en [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
