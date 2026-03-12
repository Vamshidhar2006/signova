from googletrans import Translator

translator = Translator()

def translate_text(text, language):

    lang_map = {
        "Hindi": "hi",
        "Telugu": "te",
        "Kannada": "kn",
        "Tamil": "te"
    }

    target_lang = lang_map.get(language)

    result = translator.translate(text, dest=target_lang)

    return result.text