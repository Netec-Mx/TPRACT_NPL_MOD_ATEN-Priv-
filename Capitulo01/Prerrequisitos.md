# Prerrequisitos del equipo

Este archivo es para quien **prepara** el equipo antes del taller (tecnología o facilitador).

Quien hace el taller no instala programas. Solo abre Visual Studio Code y sigue el [taller](README.md).

Al terminar esta guía, el equipo queda así:

- Windows Server con Python 3.11.9 y Visual Studio Code.
- Un entorno de Python en `C:\Taller\entorno`, con las librerías del taller.
- Visual Studio Code abre los archivos `.py` con ese Python.
- Hay salida a internet hacia Hugging Face y PyTorch (se usa durante el taller, no ahora).

## Equipo mínimo

| Recurso | Mínimo | Recomendado |
|---------|--------|-------------|
| Sistema | Windows Server 2019 o posterior | Windows Server 2022 |
| CPU | 4 núcleos | 8 núcleos |
| RAM | 16 GB | 32 GB |
| Disco libre | 20 GB | 30 GB |
| Internet | 10 Mbps, por cable (Ethernet) | 50 Mbps, por cable (Ethernet) |

La tarjeta de video no es necesaria. El taller corre en CPU.

## Sitios que deben estar permitidos

Durante el taller el participante descarga dos modelos de lenguaje. El firewall y el proxy del servidor deben permitir:

- `https://www.python.org`
- `https://code.visualstudio.com`
- `https://pypi.org`
- `https://files.pythonhosted.org`
- `https://download.pytorch.org`
- `https://huggingface.co`
- `https://cdn-lfs.huggingface.co`

## 1. Instalar Python 3.11.9

1. Descargue el instalador de 64 bits:

   [https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe](https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe)

2. Ejecútelo como administrador.
3. En la primera pantalla marque **Add python.exe to PATH**.
4. Elija **Customize installation**.
5. Deje marcadas las opciones por defecto y pulse **Next**.
6. Marque **Install Python 3.11 for all users**.
7. En **Customize install location** escriba:

   ```text
   C:\Program Files\Python311
   ```

8. Pulse **Install**.
9. Al final, si aparece **Disable path length limit**, púlselo. Los modelos usan rutas largas y en Windows Server fallan si ese límite sigue activo.

Compruebe en PowerShell:

```powershell
py -3.11 --version
```

Debe mostrar exactamente `Python 3.11.9`. Si aparece otra versión 3.11 (por ejemplo `Python 3.11.4`), desinstálela desde **Configuración > Aplicaciones** y vuelva a instalar la 3.11.9. No use Python 3.10 ni 3.12: el taller se probó con 3.11.9.

## 2. Instalar Visual Studio Code

1. Descargue el instalador de sistema (System Installer) de 64 bits desde [https://code.visualstudio.com/download](https://code.visualstudio.com/download).
2. Ejecútelo como administrador.
3. Marque **Add to PATH** y **Register Code as an editor for supported file types**.
4. Termine la instalación.

## 3. Instalar la extensión de Python

1. Abra Visual Studio Code.
2. En la barra izquierda pulse **Extensiones** (icono de cuadrados).
3. Busque **Python**.
4. Instale la extensión publicada por **Microsoft** (identificador `ms-python.python`).

No hace falta instalar Jupyter. El taller se ejecuta en la terminal de Visual Studio Code.

## 4. Permitir el entorno de Python en PowerShell

PowerShell, por defecto, puede bloquear la activación del entorno. En una ventana de PowerShell **como administrador**:

```powershell
Set-ExecutionPolicy -Scope LocalMachine -ExecutionPolicy RemoteSigned
```

Confirme con `S`.

## 5. Crear la carpeta del taller y el entorno

En PowerShell:

```powershell
New-Item -ItemType Directory -Force -Path "C:\Taller" | Out-Null
py -3.11 -m venv C:\Taller\entorno
```

Active el entorno:

```powershell
C:\Taller\entorno\Scripts\Activate.ps1
```

El texto de la línea debe empezar por `(entorno)`.

Deje pip en la versión 24.0, la que se probó con el taller. Python 3.11.9 ya la trae, así que lo normal es que el mensaje diga que el requisito ya está cumplido (`Requirement already satisfied`):

```powershell
python -m pip install "pip==24.0" --disable-pip-version-check
```

## 6. Instalar las librerías

> **Importante: use una conexión por cable.** En este paso se descargan PyTorch y las demás librerías, en total varios cientos de MB. Por wifi (inalámbrica) la descarga puede tardar mucho o cortarse. Conecte el equipo a la red con cable de red (Ethernet) antes de empezar. Si solo hay wifi, acérquese al módem y no cierre la ventana de PowerShell mientras descarga.

Siga en la misma ventana, con el entorno activo. En los comandos de `pip` se agrega la opción `--disable-pip-version-check`, que evita que pip revise si hay versiones más nuevas, para que no aparezcan avisos de actualización; no cambia lo que se instala.

Primero PyTorch para CPU (no instale la versión con CUDA: en un servidor sin tarjeta NVIDIA la instalación es mucho más pesada y no aporta en este taller):

```powershell
pip install torch==2.1.2+cpu --index-url https://download.pytorch.org/whl/cpu --disable-pip-version-check
```

Cree el archivo `C:\Taller\requirements.txt` con este contenido exacto:

```text
transformers==4.38.2
sentencepiece==0.2.0
datasets==2.18.0
accelerate==0.27.2
evaluate==0.4.1
rouge-score==0.1.2
PyPDF2==3.0.1
nltk==3.8.1
matplotlib==3.8.3
seaborn==0.13.2
numpy==1.26.4
pandas==2.2.1
scikit-learn==1.4.1.post1
tokenizers==0.15.2
pyarrow==15.0.2
```

`pyarrow` va fijo porque las versiones más nuevas, que pip elegiría por su cuenta, requieren NumPy 2 y hacen fallar el paso de resúmenes del taller.

Instálelo:

```powershell
pip install -r C:\Taller\requirements.txt --disable-pip-version-check
```

La descarga puede tardar varios minutos.

> **Aviso sobre lo que verá en pantalla:**
>
> - Al final aparece una línea larga que empieza con `Successfully installed`. Además de las librerías de la lista, menciona otros paquetes que ellas necesitan (por ejemplo `huggingface-hub`, `safetensors` o `pyarrow`), cada uno con su propio número de versión. Es normal. Lo importante es que en esa lista aparezcan las librerías de `requirements.txt` con las versiones indicadas.
> - **No actualice pip ni las librerías.** Si en algún momento ve un mensaje que sugiere una versión más reciente, ignórelo. El taller se probó con las versiones que instalan estos comandos (pip 24.0, PyTorch 2.1.2+cpu y las librerías de la lista); use esas.

## 7. Dejar ese Python como el de Visual Studio Code

Así el participante no tiene que buscar el intérprete.

1. En Visual Studio Code pulse `Ctrl + Shift + P`.
2. Escriba `Preferences: Open User Settings (JSON)` y ábralo.
3. Agregue esta línea dentro de las llaves (si ya hay otras líneas, separe con coma):

```json
"python.defaultInterpreterPath": "C:\\Taller\\entorno\\Scripts\\python.exe"
```

4. Guarde con `Ctrl + S`.

## 8. Checklist final

Use esta lista para confirmar que el equipo quedó bien preparado. Siga los puntos en orden y marque cada casilla cuando haya hecho lo que indica y vea el resultado esperado. Si un resultado no coincide, vuelva al paso señalado entre paréntesis. Las casillas se marcan con un clic en la página del taller; las marcas se guardan solo en su navegador y siguen ahí si vuelve a abrir la página.

### Python y librerías

Cierre PowerShell, ábralo de nuevo y ejecute cada comando por separado.

- [ ] Ejecute `py -3.11 --version`. Debe mostrar exactamente `Python 3.11.9` (paso 1).
- [ ] Ejecute `C:\Taller\entorno\Scripts\python.exe --version`. Debe mostrar `Python 3.11.9`, lo que confirma que el entorno se creó con esa versión (paso 5).
- [ ] Ejecute `C:\Taller\entorno\Scripts\python.exe -m pip --version`. Debe mostrar `pip 24.0` y una ruta que contiene `C:\Taller\entorno` (paso 5).
- [ ] Ejecute este comando. Debe mostrar `torch 2.1.2+cpu`, `transformers 4.38.2`, `nltk 3.8.1`, `evaluate 0.4.1`, `scikit-learn 1.4.1.post1`, `matplotlib 3.8.3` y `PyPDF2 3.0.1` (paso 6):

  ```powershell
  C:\Taller\entorno\Scripts\python.exe -c "import torch, transformers, nltk, evaluate, sklearn, matplotlib, PyPDF2; print('torch', torch.__version__); print('transformers', transformers.__version__); print('nltk', nltk.__version__); print('evaluate', evaluate.__version__); print('scikit-learn', sklearn.__version__); print('matplotlib', matplotlib.__version__); print('PyPDF2', PyPDF2.__version__)"
  ```

- [ ] Ejecute `Get-ExecutionPolicy -Scope LocalMachine`. Debe mostrar `RemoteSigned` (paso 4).
- [ ] Ejecute `Get-ItemPropertyValue "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled`. Debe mostrar `1`, que es lo que deja la opción **Disable path length limit** (paso 1).
- [ ] Ejecute `(Invoke-WebRequest https://huggingface.co -UseBasicParsing -Method Head).StatusCode`. Debe mostrar `200`: el participante podrá descargar los modelos durante el taller (sección [Sitios que deben estar permitidos](#sitios-que-deben-estar-permitidos)).

### Visual Studio Code

- [ ] En PowerShell, ejecute `code --version`. Debe mostrar un número de versión (paso 2).
- [ ] En PowerShell, ejecute `code --list-extensions`. La lista debe incluir `ms-python.python` (paso 3).
- [ ] Abra Visual Studio Code, seleccione **Archivo > Abrir carpeta** y elija `C:\Taller`. Abra la terminal con **Terminal > Nueva terminal** y ejecute `python --version`. Debe mostrar `Python 3.11.9`. Si muestra otra versión, la terminal no está usando `C:\Taller\entorno` (paso 7).
- [ ] En esa misma terminal, ejecute este comando. Debe mostrar `Entorno listo`, `2.1.2+cpu` y `4.38.2` (pasos 6 y 7):

  ```powershell
  python -c "import torch, transformers, nltk, evaluate, sklearn, matplotlib, PyPDF2; print('Entorno listo'); print(torch.__version__); print(transformers.__version__)"
  ```

Cuando todas las casillas estén marcadas, el equipo está listo para el taller.

No descargue los modelos de lenguaje en este momento. Esa descarga forma parte del taller.

## Si algo falla

| Lo que aparece | Qué hacer |
|----------------|-----------|
| `py` no se reconoce | Vuelva a instalar Python y marque **Add python.exe to PATH**. Cierre y abra PowerShell. |
| La activación del entorno está deshabilitada | Repita el paso 4 en PowerShell como administrador. |
| `No matching distribution found` para `torch` | Confirme que el comando usa el índice `https://download.pytorch.org/whl/cpu` y que el proxy deja pasar ese sitio. |
| Error al instalar `sentencepiece` | Instale [Microsoft Visual C++ Redistributable 2015-2022 x64](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) y repita `pip install -r C:\Taller\requirements.txt`. |
| Rutas demasiado largas al usar el taller | En el instalador de Python pulse **Disable path length limit**, o habilite rutas largas en la directiva del sistema. |
| El participante ve otro Python | Repita el paso 7. El archivo debe ser `C:\Taller\entorno\Scripts\python.exe`. |
