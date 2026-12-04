# Subir resultados desde la laptop

Cada carpeta escribe sus resultados como JSON pequeños (`ground.json`, `bands.json`,
`compare.json`, `site_*.json`, `report.json`) y PNG (`compare.png`). Esos sí se suben;
`.gpw`, trayectorias y setups no (ver `.gitignore`).

```bash
cd ~/Cc                                   # el clon del repo en la laptop
git pull --rebase origin main             # antes de empezar y antes de subir
# ... correr run.sh de la carpeta ...
git add packages/tbkit/validation/legion/<carpeta>
git commit -m "legion: <carpeta> <qué terminó>"
git pull --rebase origin main && git push origin main
```

Solo se tocan archivos dentro de `validation/legion/`: el `pull --rebase` no choca con lo que
se sube desde la otra sesión. Los `.txt` de GPAW (`ground.txt`, `bands.txt`) se suben si
pesan menos de ~2 MB: traen el tiempo y la memoria de cada SCF.
