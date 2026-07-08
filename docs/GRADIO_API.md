# Gradio API

Build or launch the UI:

```python
demo = project.build_gradio(title="River Warning")
project.launch_river_style(share=True, api=True)
```

The predict endpoint is exposed as `/predict`:

```python
from gradio_client import Client
client = Client("GRADIO_URL")
client.predict("501060 - DRESDEN", "+14 days", api_name="/predict")
```

Arabic RTL interface:

```python
project.launch_river_style(
    title="TorchRiver",
    lang="ar",
    direction="rtl",
    labels={"predict_button": "توقّع الآن"},
    share=True,
    api=True,
)
```
