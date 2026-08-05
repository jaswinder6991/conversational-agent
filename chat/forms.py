from django import forms


class TurnForm(forms.Form):
    message = forms.CharField(widget=forms.Textarea(attrs={"rows": 2, "autofocus": True}), max_length=4000)
    turn_index = forms.IntegerField(widget=forms.HiddenInput)
