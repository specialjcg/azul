module Home exposing
    ( Level(..)
    , Model
    , Msg
    , Outcome(..)
    , init
    , simulations
    , update
    , view
    )

{-| The first page: play against the AI at a chosen level, or open a
session for friends, or join one by its code.
-}

import Html exposing (Html, button, div, form, h2, input, label, option, p, section, select, text)
import Html.Attributes exposing (attribute, class, disabled, maxlength, placeholder, selected, value)
import Html.Events exposing (onClick, onInput, onSubmit)
import Session


{-| Strength of the AI, from the number of simulations the browser searches.
-}
type Level
    = Easy
    | Medium
    | Strong


levels : List Level
levels =
    [ Easy, Medium, Strong ]


simulations : Level -> Int
simulations level =
    case level of
        Easy ->
            50

        Medium ->
            200

        Strong ->
            400


levelName : Level -> String
levelName level =
    case level of
        Easy ->
            "Facile"

        Medium ->
            "Moyen"

        Strong ->
            "Fort"


type alias Model =
    { level : Level
    , code : String
    }


init : Model
init =
    { level = Medium, code = "" }


type Msg
    = SetLevel String
    | SetCode String
    | Play
    | Create
    | Join


{-| What the page asks of the application once a choice is made.
-}
type Outcome
    = Stay Model
    | PlayAgainstAi Int
    | CreateSession
    | JoinSession String


update : Msg -> Model -> Outcome
update msg model =
    case msg of
        SetLevel name ->
            Stay { model | level = levelNamed name |> Maybe.withDefault model.level }

        SetCode code ->
            Stay { model | code = code }

        Play ->
            PlayAgainstAi (simulations model.level)

        Create ->
            CreateSession

        Join ->
            Session.codeFromInput model.code
                |> Maybe.map JoinSession
                |> Maybe.withDefault (Stay model)


levelNamed : String -> Maybe Level
levelNamed name =
    List.filter (\level -> levelName level == name) levels |> List.head



-- VIEW


view : Model -> Html Msg
view model =
    div [ class "home" ]
        [ p [ class "home-intro muted" ]
            [ text "Draftez des tuiles, remplissez vos lignes, décorez votre mur. Jouez contre le réseau entraîné par auto-apprentissage, ou entre amis." ]
        , div [ class "online" ]
            [ aiCard model
            , createCard
            , joinCard model
            ]
        ]


aiCard : Model -> Html Msg
aiCard model =
    section [ class "panel" ]
        [ h2 [] [ text "Contre l'IA" ]
        , p [ class "muted" ] [ text "Une partie à deux contre le réseau, qui calcule dans votre navigateur." ]
        , label []
            [ text "Niveau "
            , select [ onInput SetLevel, attribute "aria-label" "Niveau de l'IA" ]
                (List.map (levelOption model.level) levels)
            ]
        , button [ class "action", onClick Play ] [ text "Jouer" ]
        ]


levelOption : Level -> Level -> Html Msg
levelOption chosen level =
    option [ value (levelName level), selected (level == chosen) ]
        [ text (levelName level ++ " (" ++ String.fromInt (simulations level) ++ " simulations)") ]


createCard : Html Msg
createCard =
    section [ class "panel" ]
        [ h2 [] [ text "Créer un salon" ]
        , p [ class "muted" ] [ text "De 2 à 4 joueurs, humains ou IA. Partagez le code ou le lien du salon." ]
        , button [ class "action", onClick Create ] [ text "Créer" ]
        ]


joinCard : Model -> Html Msg
joinCard model =
    section [ class "panel" ]
        [ h2 [] [ text "Rejoindre un salon" ]
        , p [ class "muted" ] [ text "Entrez le code à 6 caractères reçu d'un ami." ]
        , form [ class "join", onSubmit Join ]
            [ input
                [ class "code-input"
                , placeholder "ABC234"
                , maxlength 6
                , value model.code
                , onInput SetCode
                , attribute "aria-label" "Code du salon"
                ]
                []
            , button [ class "action", disabled (Session.codeFromInput model.code == Nothing) ]
                [ text "Rejoindre" ]
            ]
        ]
