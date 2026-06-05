from kivy.app import App
from kivy.uix.label import Label

class MCWrapperApp(App):
    def build(self):
        return Label(text='MCWrapper Android App is running!')

if __name__ == '__main__':
    MCWrapperApp().run()