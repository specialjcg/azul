module View.Factories exposing (Config, view)

import Html exposing (Html, button, div, span, text)
import Html.Attributes exposing (class, classList, disabled)
import Html.Events exposing (onClick)
import Types exposing (Color, Game, Move, Selection)
import View.Tile as Tile


{-| `onPick` is `Nothing` while the human may not take tiles.
-}
type alias Config msg =
    { selection : Maybe Selection
    , hint : Maybe Move
    , onPick : Maybe (Maybe Int -> Color -> msg)
    }


view : Config msg -> Game -> Html msg
view config game =
    let
        factories =
            List.indexedMap (\index tiles -> source config (Just index) tiles []) game.factories

        token =
            if game.firstPlayerTokenInCenter then
                [ Tile.firstPlayerToken ]

            else
                []
    in
    div [ class "factories" ]
        (factories ++ [ source config Nothing game.center token ])


source : Config msg -> Maybe Int -> List Color -> List (Html msg) -> Html msg
source config factory tiles extra =
    div
        [ classList
            [ ( "source", True )
            , ( "center", factory == Nothing )
            ]
        ]
        [ span [ class "source-label" ] [ text (Tile.sourceLabel factory) ]
        , div [ class "source-tiles" ] (extra ++ List.map (pickable config factory) tiles)
        ]


pickable : Config msg -> Maybe Int -> Color -> Html msg
pickable config factory color =
    let
        isSelected =
            config.selection == Just { factory = factory, color = color }

        isHinted =
            Maybe.map (\hint -> hint.factory == factory && hint.color == color) config.hint
                |> Maybe.withDefault False

        tile =
            Tile.tile [ classList [ ( "selected", isSelected ), ( "hinted", isHinted ) ] ] color
    in
    case config.onPick of
        Just onPick ->
            button [ class "tile-button", onClick (onPick factory color) ] [ tile ]

        Nothing ->
            button [ class "tile-button", disabled True ] [ tile ]
