module View.Tile exposing (colorName, empty, firstPlayerToken, moveLabel, sourceLabel, tile)

import Html exposing (Attribute, Html, div, text)
import Html.Attributes exposing (class, title)
import Types exposing (Color(..), Move)


colorClass : Color -> String
colorClass color =
    case color of
        Blue ->
            "tile-blue"

        Yellow ->
            "tile-yellow"

        Red ->
            "tile-red"

        Black ->
            "tile-black"

        White ->
            "tile-white"


colorName : Color -> String
colorName color =
    case color of
        Blue ->
            "bleu"

        Yellow ->
            "jaune"

        Red ->
            "rouge"

        Black ->
            "noir"

        White ->
            "blanc"


tile : List (Attribute msg) -> Color -> Html msg
tile attributes color =
    div (class "tile" :: class (colorClass color) :: title (colorName color) :: attributes) []


empty : List (Attribute msg) -> Html msg
empty attributes =
    div (class "tile empty" :: attributes) []


firstPlayerToken : Html msg
firstPlayerToken =
    div [ class "tile token", title "premier joueur" ] [ text "1" ]


sourceLabel : Maybe Int -> String
sourceLabel factory =
    case factory of
        Just index ->
            "F" ++ String.fromInt (index + 1)

        Nothing ->
            "Centre"


moveLabel : Move -> String
moveLabel chosen =
    let
        destination =
            case chosen.line of
                Just index ->
                    "ligne " ++ String.fromInt (index + 1)

                Nothing ->
                    "plancher"
    in
    sourceLabel chosen.factory ++ " · " ++ colorName chosen.color ++ " → " ++ destination
