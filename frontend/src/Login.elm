module Login exposing (Mode(..), Model, Msg(..), Outcome(..), init, update, view)

{-| Log in or sign up with an eigenplay account, without leaving Azul: the
account and its session are shared with the other eigenplay games.
-}

import Api
import Html exposing (Html, button, div, form, h2, input, label, p, section, text)
import Html.Attributes exposing (attribute, class, disabled, type_, value)
import Html.Events exposing (onClick, onInput, onSubmit)


type Mode
    = SignIn
    | SignUp


{-| `refusal` says why the last attempt failed; `sending` is set while it
waits for the answer.
-}
type alias Model =
    { mode : Mode
    , email : String
    , username : String
    , password : String
    , refusal : Maybe String
    , sending : Bool
    }


type Msg
    = Choose Mode
    | SetEmail String
    | SetUsername String
    | SetPassword String
    | Submit
    | Cancel
    | Answered (Result String String)


{-| The form after a message: still open, closed, or closed on the name of
the account logged in.
-}
type Outcome
    = Open Model
    | Closed
    | LoggedIn String


init : Model
init =
    { mode = SignIn, email = "", username = "", password = "", refusal = Nothing, sending = False }


update : Msg -> Model -> ( Outcome, Cmd Msg )
update msg model =
    case msg of
        Choose mode ->
            ( Open { model | mode = mode, refusal = Nothing }, Cmd.none )

        SetEmail email ->
            ( Open { model | email = email }, Cmd.none )

        SetUsername username ->
            ( Open { model | username = username }, Cmd.none )

        SetPassword password ->
            ( Open { model | password = password }, Cmd.none )

        Submit ->
            if model.sending || not (complete model) then
                ( Open model, Cmd.none )

            else
                ( Open { model | sending = True, refusal = Nothing }, send model )

        Cancel ->
            ( Closed, Cmd.none )

        Answered (Ok username) ->
            ( LoggedIn username, Cmd.none )

        Answered (Err refusal) ->
            ( Open { model | sending = False, refusal = Just refusal }, Cmd.none )


complete : Model -> Bool
complete model =
    let
        filled answer =
            not (String.isEmpty (String.trim answer))
    in
    filled model.email
        && filled model.password
        && (model.mode == SignIn || filled model.username)


send : Model -> Cmd Msg
send model =
    case model.mode of
        SignIn ->
            Api.login { email = String.trim model.email, password = model.password } Answered

        SignUp ->
            Api.register
                { email = String.trim model.email
                , username = String.trim model.username
                , password = model.password
                }
                Answered



-- VIEW


view : Model -> Html Msg
view model =
    section [ class "panel login" ]
        [ h2 []
            [ text
                (case model.mode of
                    SignIn ->
                        "Se connecter"

                    SignUp ->
                        "Créer un compte"
                )
            ]
        , p [ class "muted" ] [ text "Un compte eigenplay sert aussi aux autres jeux du site." ]
        , form [ class "login-form", onSubmit Submit ]
            (field "E-mail" "email" "email" model.email SetEmail
                :: (case model.mode of
                        SignIn ->
                            []

                        SignUp ->
                            [ field "Pseudo" "text" "username" model.username SetUsername ]
                   )
                ++ [ field "Mot de passe"
                        "password"
                        (case model.mode of
                            SignIn ->
                                "current-password"

                            SignUp ->
                                "new-password"
                        )
                        model.password
                        SetPassword
                   , case model.mode of
                        SignIn ->
                            text ""

                        SignUp ->
                            p [ class "muted" ] [ text Api.passwordRules ]
                   , case model.refusal of
                        Just refusal ->
                            p [ class "error" ] [ text refusal ]

                        Nothing ->
                            text ""
                   , div [ class "login-actions" ]
                        [ button [ class "action", type_ "submit", disabled (model.sending || not (complete model)) ]
                            [ text
                                (case model.mode of
                                    SignIn ->
                                        "Se connecter"

                                    SignUp ->
                                        "Créer le compte"
                                )
                            ]
                        , button [ class "secondary", type_ "button", onClick Cancel ] [ text "Annuler" ]
                        ]
                   ]
            )
        , case model.mode of
            SignIn ->
                button [ class "link", onClick (Choose SignUp) ] [ text "Pas encore de compte ? En créer un" ]

            SignUp ->
                button [ class "link", onClick (Choose SignIn) ] [ text "Déjà un compte ? Se connecter" ]
        ]


field : String -> String -> String -> String -> (String -> Msg) -> Html Msg
field name kind autocomplete current toMsg =
    label [ class "login-field" ]
        [ text name
        , input [ type_ kind, attribute "autocomplete" autocomplete, value current, onInput toMsg ] []
        ]
